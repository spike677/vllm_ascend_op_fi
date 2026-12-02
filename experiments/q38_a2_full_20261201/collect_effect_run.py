"""Fetch original scalar receipts and review them without rewriting the originals.

Short local filenames avoid Windows MAX_PATH. The mapping records original
names and hashes; only an in-memory copy of reference paths is re-rooted.
"""
import argparse,copy,hashlib,io,json,subprocess,sys,tarfile
from pathlib import Path


def collect(remote,target):
    if not remote.startswith('/home/dcat-q38-full-20261201/p1-') or '..' in remote:
        raise ValueError('PROJECT_EVIDENCE_ROOT_REQUIRED')
    code='''import io,pathlib,sys,tarfile
r=pathlib.Path(ROOT)
assert r.name=='evidence' and r.is_dir()
assert (r.parent/'exit.json').is_file() and (r.parent.parent/'summary.json').is_file(), 'WINDOW_NOT_COMPLETE_USE_INSPECTION_ONLY'
files={p.name:p for p in r.glob('*.json') if p.is_file()}
files['source_manifest.json']=r.parent.parent/'source/source_manifest.json'
for name in ('summary.json','isolation.jsonl'):
 p=r.parent.parent/name
 if p.is_file():files[name]=p
# Native 20's complete three-cycle controls are 650 MB. Preserve all originals,
# including legacy controls, with an explicit bounded 768 MiB transfer budget.
assert sum(p.stat().st_size for p in files.values())<=768*1024*1024, 'EVIDENCE_TRANSFER_BUDGET_EXCEEDED'
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as t:
 for name,p in sorted(files.items()):t.add(p,arcname=name,recursive=False)
sys.stdout.buffer.write(buf.getvalue())
'''.replace('ROOT',repr(remote))
    result=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr.decode('utf8',errors='replace'))
    target.mkdir(parents=True,exist_ok=False);mapping={}
    with tarfile.open(fileobj=io.BytesIO(result.stdout),mode='r:gz') as archive:
        for index,member in enumerate(archive):
            if not member.isfile() or Path(member.name).name!=member.name:raise ValueError('REGULAR_FLAT_RECEIPTS_ONLY')
            raw=archive.extractfile(member).read();local=f'r{index}.json'
            (target/local).write_bytes(raw)
            mapping[member.name]=dict(local=local,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    (target/'sources.json').write_text(json.dumps(dict(remote=remote,files=mapping),indent=2)+'\n',encoding='utf8')
    return mapping


def review(target,mapping):
    repo=Path(__file__).resolve().parents[2];sys.path[:0]=[str(repo),str(repo/'src')]
    from tools.effect_consistency import review_files
    results=[]
    for name,entry in mapping.items():
        if not name.startswith('effect_') or name.endswith('_page.json'):continue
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
        result=review_files(local)
        result.update(original=dict(remote_name=name,**entry),source_manifest_sha256=hashlib.sha256(
            (target/mapping['source_manifest.json']['local']).read_bytes()).hexdigest(),
            reviewer_sha256=hashlib.sha256((repo/'dcatpfi_tools/effect_consistency.py').read_bytes()).hexdigest(),
            reviewer_files={name:hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in (
                'dcatpfi_tools/effect_consistency.py','dcatpfi_tools/effect_recovery.py',
                'dcatpfi_tools/effect_modalities.py','dcatpfi_tools/records.py','tools/effect_consistency.py')},
            scope='DEVELOPMENT_ONLY_FINAL_IDENTITY_REGRESSION_REQUIRED')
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
    p=argparse.ArgumentParser();p.add_argument('remote');p.add_argument('target',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    mapping=collect(a.remote,a.target);results=compact(review(a.target,mapping),a.target/'review-full.json')
    with a.output.open('x',encoding='utf8') as f:json.dump(results,f,indent=2);f.write('\n')
    print(json.dumps([dict(status=r['status'],issues=r['issues'],owners=r.get('owners'),source_manifest_sha256=r['source_manifest_sha256']) for r in results]))
    raise SystemExit(not results or any(r['status']!='PASSED' for r in results))
