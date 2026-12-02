"""Fetch original scalar receipts and review them without rewriting the originals.

Short local filenames avoid Windows MAX_PATH. The mapping records original
names and hashes; only an in-memory copy of reference paths is re-rooted.
"""
import argparse,copy,hashlib,io,json,subprocess,sys,tarfile
from pathlib import Path


def selected_receipts(root,effect):
    """One mechanism's complete three-cycle originals in a shared service.

    Larger unrelated legacy receipts remain on the host. Never trim a requested
    cycle or its scalar record to meet the transfer limit.
    """
    if Path(effect).name!=effect or not effect.startswith('effect_') or not effect.endswith('.json'):
        raise ValueError('FLAT_EFFECT_RECEIPT_NAME_REQUIRED')
    raw=(root/effect).read_bytes();record=json.loads(raw)
    if record.get('schema')!='dcat.effect.raw.v1':raise ValueError('EFFECT_RAW_RECEIPT_REQUIRED')
    scopes=record.get('scopes',[])+([record['reopen_scope']] if record.get('reopen_scope') else [])
    if len(scopes)!=(1 if record.get('cross_process_only') is True else 3):raise ValueError('THREE_COMPLETE_CYCLES_REQUIRED')
    files={effect:root/effect}
    if record.get('identity',{}).get('mechanism')=='quant.batch_shared_scale':
        negative=root/'product_batch_canary_negative.json'
        if not negative.is_file() or negative.is_symlink():
            raise ValueError('B8_SEPARATE_NEGATIVE_ORIGINAL_REQUIRED')
        files[negative.name]=negative
    for scope in scopes:
        ref=scope.get('effect_raw') or {};name=Path(ref.get('path','')).name
        if not name.startswith('EFFECT-RAW-') or not name.endswith('.json'):
            raise ValueError('SCALAR_REFERENCE_REQUIRED')
        p=root/name
        if p.is_symlink() or p.resolve().parent!=root.resolve():raise ValueError('SCALAR_OUTSIDE_EVIDENCE_ROOT')
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=ref.get('sha256'):raise ValueError('SCALAR_REFERENCE_SHA_MISMATCH')
        files[name]=p
    for field in ('service_baseline','service_closing'):
        ref=record.get(field)
        if ref is None:continue
        name=Path(ref.get('path','')).name;p=root/name
        if p.is_symlink() or p.resolve().parent!=root.resolve():raise ValueError('SERVICE_ORIGINAL_OUTSIDE_EVIDENCE_ROOT')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=ref.get('sha256'):raise ValueError('SERVICE_ORIGINAL_SHA_MISMATCH')
        files[name]=p
    # Item closing certifies a separate, immutable pre-closing result. It is
    # needed to recompute the proof even if the shared service is still alive.
    closing=record.get('service_closing')
    if closing:
        pending=[files[Path(closing['path']).name]];seen=set()
        while pending:
            proof=pending.pop()
            if proof.name in seen:continue
            seen.add(proof.name);value=json.loads(proof.read_bytes())
            refs=list(value.get('completed_items',[]))
            if value.get('mechanism')==record.get('identity',{}).get('mechanism') and value.get('completed_result'):
                refs.append(value['completed_result'])
            for ref in refs:
                name=Path(ref.get('path','')).name;p=root/name
                if p.is_symlink() or p.resolve().parent!=root.resolve():raise ValueError('CLOSING_DEPENDENCY_OUTSIDE_EVIDENCE_ROOT')
                if hashlib.sha256(p.read_bytes()).hexdigest()!=ref.get('sha256'):raise ValueError('CLOSING_DEPENDENCY_SHA_MISMATCH')
                files[name]=p;pending.append(p)
    page=root/(effect.removesuffix('.json')+'_page.json')
    if page.exists():files[page.name]=page
    return files


def collect(remote,target,effect=None,*,closed_item=False):
    if not remote.startswith('/home/dcat-q38-full-20261201/p1-') or '..' in remote:
        raise ValueError('PROJECT_EVIDENCE_ROOT_REQUIRED')
    import inspect
    code='''import io,pathlib,sys,tarfile,json,hashlib
from pathlib import Path
SELECTOR
r=pathlib.Path(@@ROOT@@)
assert r.name=='evidence' and r.is_dir()
finished=(r.parent/'exit.json').is_file() and (r.parent.parent/'summary.json').is_file()
assert finished or (@@CLOSED@@ and @@EFFECT@@ is not None), 'WINDOW_NOT_COMPLETE_USE_INSPECTION_ONLY'
files=selected_receipts(r,@@EFFECT@@) if @@EFFECT@@ is not None else {p.name:p for p in r.glob('*.json') if p.is_file()}
if not finished:
 record=json.loads((r/@@EFFECT@@).read_bytes());ref=record.get('service_closing') or {}
 proof=files.get(Path(ref.get('path','')).name)
 assert proof is not None and json.loads(proof.read_bytes()).get('schema') in ('dcat.item.closing.v1','dcat.service.checkpoint.v1'), 'LIVE_COLLECTION_REQUIRES_ITEM_CLOSING'
files['source_manifest.json']=r.parent.parent/'source/source_manifest.json'
for name in ('implementation_manifest.json','tool_manifest.json'):
 p=r.parent.parent/'source'/name
 if p.is_file():files[name]=p
if finished:
 files['job-exit.json']=r.parent/'exit.json'
 for name in ('summary.json','isolation.jsonl'):
  p=r.parent.parent/name
  if p.is_file():files[name]=p
# Native 20's complete three-cycle controls are 650 MB. Preserve all originals,
# including legacy controls, with an explicit bounded 768 MiB transfer budget.
assert sum(p.stat().st_size for p in files.values())<=768*1024*1024, 'EVIDENCE_TRANSFER_BUDGET_EXCEEDED'
buf=io.BytesIO()
before={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in files.items()}
with tarfile.open(fileobj=buf,mode='w:gz') as t:
 for name,p in sorted(files.items()):t.add(p,arcname=name,recursive=False)
assert all(hashlib.sha256(p.read_bytes()).hexdigest()==before[name] for name,p in files.items()), 'ORIGINAL_CHANGED_DURING_COLLECTION_RETRY'
sys.stdout.buffer.write(buf.getvalue())
'''.replace('@@ROOT@@',repr(remote)).replace('@@EFFECT@@',repr(effect)).replace('@@CLOSED@@',repr(closed_item)).replace('SELECTOR',inspect.getsource(selected_receipts))
    result=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr.decode('utf8',errors='replace'))
    target.mkdir(parents=True,exist_ok=False);mapping={}
    with tarfile.open(fileobj=io.BytesIO(result.stdout),mode='r:gz') as archive:
        for index,member in enumerate(archive):
            if not member.isfile() or Path(member.name).name!=member.name:raise ValueError('REGULAR_FLAT_RECEIPTS_ONLY')
            raw=archive.extractfile(member).read();local=f'r{index}.json'
            (target/local).write_bytes(raw)
            mapping[member.name]=dict(local=local,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    (target/'sources.json').write_text(json.dumps(dict(remote=remote,files=mapping,
        collection_mode='CLOSED_ITEM_READONLY_WINDOW_MAY_STILL_BE_RUNNING' if closed_item else 'FINISHED_WINDOW'),indent=2)+'\n',encoding='utf8')
    return mapping


def review(target,mapping):
    repo=Path(__file__).resolve().parents[2];sys.path[:0]=[str(repo),str(repo/'src')]
    from tools.effect_consistency import review_files
    results=[]
    for name,entry in mapping.items():
        if not name.startswith('effect_') or name.endswith(('_page.json','.completed.json','.pending.json','.item-closing.json')):continue
        original=(target/entry['local']).read_bytes();raw=json.loads(original)
        if raw.get('schema')!='dcat.effect.raw.v1':continue
        # JSON parsing already creates a separate in-memory object. Avoid a
        # second copy of the large raw control receipts; files remain unchanged.
        local=raw
        for scope in local.get('scopes',[])+([local['reopen_scope']] if local.get('reopen_scope') else []):
            reference=scope.get('effect_raw')
            if reference:
                original_name=Path(reference['path']).name
                if original_name in mapping:reference['path']=str((target/mapping[original_name]['local']).resolve())
        result=review_files(local,base={n:str((target/e['local']).resolve()) for n,e in mapping.items()})
        result.update(original=dict(remote_name=name,**entry),source_manifest_sha256=hashlib.sha256(
            (target/mapping['source_manifest.json']['local']).read_bytes()).hexdigest(),
            reviewer_sha256=hashlib.sha256((repo/'dcatpfi_tools/effect_consistency.py').read_bytes()).hexdigest(),
            reviewer_files={name:hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in (
                'dcatpfi_tools/effect_consistency.py','dcatpfi_tools/effect_recovery.py',
                'dcatpfi_tools/effect_modalities.py','dcatpfi_tools/records.py','tools/effect_consistency.py')},
            scope='CONSISTENCY_REVIEW_ONLY_RELEASE_AND_FINAL_VERIFICATION_REQUIRED')
        results.append(result)
    return results


def compact(results,detail_path):
    """Keep complete review beside originals; Git keeps hashes and counts."""
    raw=(json.dumps(results,indent=2)+'\n').encode()
    with detail_path.open('xb') as f:f.write(raw)
    out=copy.deepcopy(results)
    for result in out:
        result['full_review']=dict(path=str(detail_path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        for cycle in result.get('cycles',[]):
            hits=cycle.pop('hit_locations',None)
            if hits is not None:cycle['hit_location_count']=len(hits)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('remote');p.add_argument('target',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--effect',help='Collect one complete mechanism from a shared-service window, retaining all three scalar originals')
    p.add_argument('--closed-item',action='store_true',help='Read only a hashed, independently closed item while its shared window continues')
    a=p.parse_args()
    mapping=collect(a.remote,a.target,a.effect,closed_item=a.closed_item);results=compact(review(a.target,mapping),a.target/'review-full.json')
    with a.output.open('x',encoding='utf8') as f:json.dump(results,f,indent=2);f.write('\n')
    print(json.dumps([dict(status=r['status'],issues=r['issues'],owners=r.get('owners'),source_manifest_sha256=r['source_manifest_sha256']) for r in results]))
    raise SystemExit(not results or any(r['status']!='PASSED' for r in results))
