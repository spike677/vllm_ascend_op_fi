"""Read archived originals without extraction and verify every sealed byte."""
import hashlib,json,pathlib,tarfile


def verify(path,record):
    path=pathlib.Path(path);name=record['window']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'],'ARCHIVE_SHA'
    with tarfile.open(path,'r:gz') as archive:
        members=archive.getmembers();names=[m.name for m in members]
        assert len(names)==len(set(names)) and all(m.isfile() for m in members),'NONREGULAR_OR_DUPLICATE'
        for value in names:
            parts=pathlib.PurePosixPath(value)
            assert not parts.is_absolute() and parts.parts[0]==name and '..' not in parts.parts,'ARCHIVE_PATH'
        raw=archive.extractfile(name+'/SHA256SUMS.json').read()
        assert hashlib.sha256(raw).hexdigest()==record['original_manifest_sha256'],'ORIGINAL_MANIFEST_SHA'
        manifest=json.loads(raw);checked=set();extras=[]
        for member in members:
            relative=member.name[len(name)+1:]
            if relative not in manifest:
                extras.append(relative);continue
            h=hashlib.sha256()
            with archive.extractfile(member) as stream:
                for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
            assert h.hexdigest()==manifest[relative],'ORIGINAL_CHANGED:'+relative
            checked.add(relative)
        assert checked==set(manifest) and len(checked)==record['verified_original_files'],'MISSING_ORIGINALS'
        assert set(extras)<= {'SHA256SUMS.json','controller.log'},'UNSEALED_FILE'
    return dict(status='PASSED',window=name,archive_sha256=record['sha256'],verified_original_files=len(checked),original_manifest_sha256=record['original_manifest_sha256'],extracted=False)


if __name__=='__main__':
    import sys
    directory=pathlib.Path(sys.argv[1]);records=json.loads(pathlib.Path(sys.argv[2]).read_bytes())['records']
    result=dict(status='PASSED',records=[verify(directory/(r['window']+'-originals.tar.gz'),r) for r in records],release_ready=False)
    pathlib.Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
