import hashlib,json,os,tarfile,time,uuid
from pathlib import Path

def encoded(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def sha_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(65536),b''):digest.update(block)
    return digest.hexdigest()

def write_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        stream.write(encoded(value)+b'\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)

class EvidenceStore:
    """Append-only per-rank segmented UTF-8 stream; splits may cross JSON lines.

    records.jsonl maps each complete record to its byte interval and SHA.
    Segment manifests and record indexes live on disk, never in a growing list.
    """
    def __init__(self,root,*,owner,mechanism,rank_count,segment_bytes=1024*1024):
        if type(segment_bytes)is not int or segment_bytes<4096:raise ValueError('SEGMENT_LIMIT_INVALID')
        if not 1<=rank_count<=1024:raise ValueError('RANK_COUNT_INVALID')
        self.parent=Path(root).resolve();self.parent.mkdir(parents=True,exist_ok=True)
        self.path=self.parent/('session-'+uuid.uuid4().hex);self.path.mkdir()
        self.record_index=self.path/'records.jsonl';self.segment_index=self.path/'segments.jsonl'
        self.limit=segment_bytes;self.writers={};self.records=0;self.total_bytes=0
        self.metadata=dict(schema='dcat.reference.evidence.v1',owner=owner,mechanism=mechanism,
            rank_count=rank_count,segment_bytes=segment_bytes,active=True,classification=None,
            exported=False,created_ns=time.time_ns())
        write_json(self.path/'session.json',self.metadata)
    def _writer(self,rank):
        if type(rank)is not int or not 0<=rank<self.metadata['rank_count']:raise ValueError('EVIDENCE_RANK_INVALID')
        if rank not in self.writers:self.writers[rank]=dict(segment=0,size=0,hash=hashlib.sha256(),stream=None)
        state=self.writers[rank]
        if state['stream'] is None:
            folder=self.path/f'rank-{rank}'/f"{state['segment']//1000:06d}";folder.mkdir(parents=True,exist_ok=True)
            state['path']=folder/f"{state['segment']:09d}.jsonl.part"
            state['stream']=state['path'].open('xb')
        return state
    def _seal(self,rank):
        state=self.writers[rank]
        if state['stream'] is None:return
        stream=state['stream'];stream.flush();os.fsync(stream.fileno());stream.close()
        row=dict(rank=rank,segment=state['segment'],path=state['path'].relative_to(self.path).as_posix(),
                 bytes=state['size'],sha256=state['hash'].hexdigest())
        with self.segment_index.open('ab') as index:index.write(encoded(row)+b'\n')
        state.update(segment=state['segment']+1,size=0,hash=hashlib.sha256(),stream=None)
    def append(self,rank,value):
        if not self.metadata['active']:raise ValueError('EVIDENCE_SESSION_CLOSED')
        state=self._writer(rank);start=[state['segment'],state['size']]
        digest=hashlib.sha256();length=0
        encoder=json.JSONEncoder(ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
        for text in encoder.iterencode(value):
            raw=text.encode()
            for offset in range(0,len(raw),65536):
                block=raw[offset:offset+65536];digest.update(block);length+=len(block)
                while block:
                    state=self._writer(rank);part=block[:self.limit-state['size']];block=block[len(part):]
                    state['stream'].write(part);state['hash'].update(part);state['size']+=len(part);self.total_bytes+=len(part)
                    if state['size']==self.limit:self._seal(rank)
        state=self._writer(rank);state['stream'].write(b'\n');state['hash'].update(b'\n');state['size']+=1;self.total_bytes+=1
        end=[state['segment'],state['size']];state['stream'].flush()
        if state['size']==self.limit:self._seal(rank)
        record=dict(rank=rank,ordinal=self.records,start=start,end=end,bytes=length,sha256=digest.hexdigest())
        with self.record_index.open('ab') as index:
            index.write(encoded(record)+b'\n');index.flush()
        self.records+=1
        return record
    def protect(self,classification):
        if classification in ('B','C','UNCLASSIFIED'):
            self.metadata['classification']=classification
            write_json(self.path/'session.json',self.metadata)
    def close(self,receipt):
        for rank in self.writers:self._seal(rank)
        self.metadata.update(active=False,closed_ns=time.time_ns(),records=self.records,evidence_bytes=self.total_bytes)
        write_json(self.path/'session.json',self.metadata);write_json(self.path/'recovery.json',receipt)
        archive=self.parent/(self.path.name+'.tar.gz')
        def files(directory):
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_symlink():raise ValueError('EVIDENCE_SYMLINK_REFUSED')
                    if entry.is_dir():yield from files(Path(entry.path))
                    elif entry.is_file():yield Path(entry.path)
        with tarfile.open(str(archive),'w|gz') as tar:
            for path in files(self.path):
                tar.add(path,arcname=path.relative_to(self.path).as_posix(),recursive=False)
                tar.members.clear()  # streaming writer needs no growing index
        result=dict(path=str(archive),sha256=sha_file(archive),bytes=archive.stat().st_size,records=self.records)
        write_json(self.path/'archive.json',result)
        return result

    def suspend(self):
        """Close files on shutdown without marking an unsafe session complete."""
        for rank in self.writers:self._seal(rank)

def page(session,*,rank,segment=0,offset=0,max_bytes=49152):
    """Separate evidence command: bounded raw page, independent of query/clean."""
    import base64
    root=Path(session).resolve();metadata=json.loads((root/'session.json').read_bytes())
    if (type(rank)is not int or not 0<=rank<metadata['rank_count'] or type(segment)is not int or segment<0
            or type(offset)is not int or offset<0 or not 1<=max_bytes<=49152):raise ValueError('PAGE_RANGE_INVALID')
    path=root/f'rank-{rank}'/f'{segment//1000:06d}'/f'{segment:09d}.jsonl.part'
    if path.is_symlink() or not path.resolve().is_relative_to(root):raise ValueError('PAGE_PATH_INVALID')
    with path.open('rb') as stream:stream.seek(offset);raw=stream.read(max_bytes)
    return dict(rank=rank,segment=segment,offset=offset,bytes=len(raw),base64=base64.b64encode(raw).decode(),
        page_sha256=hashlib.sha256(raw).hexdigest(),next_offset=offset+len(raw),
        segment_eof=offset+len(raw)>=path.stat().st_size,may_split_json_record=True)

def rotate(root,*,keep_sessions=20,max_bytes=5*1024**3):
    """Only completed exported-or-nonfailure archives created by this host."""
    import shutil
    if keep_sessions<0 or max_bytes<0:raise ValueError('RETENTION_LIMIT_INVALID')
    root=Path(root).resolve();candidates=[]
    for path in root.glob('session-*'):
        if not path.is_dir() or path.is_symlink():continue
        meta=json.loads((path/'session.json').read_bytes())
        if meta['active'] or meta.get('classification') in ('B','C','UNCLASSIFIED') and not meta.get('exported'):continue
        record_path=path/'archive.json'
        if not record_path.exists():continue
        record=json.loads(record_path.read_bytes());archive=Path(record['path']).resolve()
        if archive.parent!=root or archive.name!=path.name+'.tar.gz' or archive.is_symlink():raise ValueError('RETENTION_PATH_INVALID')
        candidates.append((meta['closed_ns'],path,archive,archive.stat().st_size))
    candidates.sort();total=sum(row[3] for row in candidates);removed=[]
    while len(candidates)>keep_sessions or total>max_bytes:
        _,path,archive,size=candidates.pop(0)
        if path.resolve().parent!=root:raise ValueError('RETENTION_PATH_INVALID')
        archive.unlink();shutil.rmtree(path);total-=size;removed.append(path.name)
    return removed

def export_archive(session,destination):
    import shutil
    root=Path(session).resolve();meta=json.loads((root/'session.json').read_bytes())
    record=json.loads((root/'archive.json').read_bytes());source=Path(record['path'])
    if meta['active'] or sha_file(source)!=record['sha256']:raise ValueError('ARCHIVE_NOT_PROVEN')
    with Path(destination).open('xb') as out,source.open('rb') as inp:shutil.copyfileobj(inp,out,65536)
    if sha_file(destination)!=record['sha256']:raise ValueError('EXPORT_SHA_MISMATCH')
    meta['exported']=True;write_json(root/'session.json',meta);return record
