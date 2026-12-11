"""Bounded S0 image extraction; run inside a digest-pinned, no-device container.

The launcher supplies reviewed source/header roots. This tool neither imports
framework packages nor downloads images, removes files, or claims S1/S2 success.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

SUFFIXES = frozenset(('.py','.pyi','.h','.hpp','.cuh','.json','.yaml','.yml','.toml','.cfg'))


def digest(path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): result.update(chunk)
    return result.hexdigest()


def checked_plan(plan):
    assert plan['schema']=='dcat.framework-extraction.v1'
    for key in ('image_id','repo_digest'):
        assert re.fullmatch(r'sha256:[0-9a-f]{64}',plan[key]), key
    assert type(plan['max_total_bytes']) is int and 0<plan['max_total_bytes']<=8*1024**3
    assert type(plan['max_file_bytes']) is int and 0<plan['max_file_bytes']<=128*1024**2
    assert plan['roots'] and len({r['name'] for r in plan['roots']})==len(plan['roots'])
    for root in plan['roots']:
        assert re.fullmatch('[a-zA-Z0-9_-]+',root['name']), 'ROOT_NAME'
        assert Path(root['path']).is_absolute() and Path(root['path']).is_dir(), 'SOURCE_ROOT'
        assert root['kind'] in ('python','headers','operator_metadata')
    for library in plan.get('symbol_files',[]):
        assert Path(library).is_absolute() and Path(library).is_file(), 'SYMBOL_FILE'
    return plan


def extract(plan, output):
    checked_plan(plan)
    output=Path(output).resolve()
    roots=[Path(r['path']).resolve() for r in plan['roots']]
    assert all(not output.is_relative_to(root) for root in roots), 'OUTPUT_INSIDE_SOURCE'
    output.mkdir(parents=True,exist_ok=False)
    records={};skipped=[];total=0
    archive=output/'sources.tar.gz'
    def add(tar,name,data,**metadata):
        nonlocal total
        assert name not in records and len(data)<=plan['max_file_bytes'], 'FILE_BUDGET_OR_DUPLICATE'
        total+=len(data)
        assert total<=plan['max_total_bytes'], 'TOTAL_EXTRACTION_BUDGET'
        member=tarfile.TarInfo(name);member.size=len(data);member.mode=0o444
        tar.addfile(member,io.BytesIO(data))
        records[name]=dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),**metadata)
    try:
        with tarfile.open(archive,'w:gz') as tar:
            for spec,root in zip(plan['roots'],roots):
                count=0
                for path in sorted(root.rglob('*')):
                    if path.is_symlink():
                        skipped.append(dict(path=str(path),reason='SYMLINK_REQUIRES_EXPLICIT_RESOLVED_ROOT'))
                        continue
                    if not path.is_file() or path.suffix.lower() not in SUFFIXES:continue
                    assert path.resolve().is_relative_to(root), 'SOURCE_PATH_ESCAPE'
                    assert path.stat().st_size<=plan['max_file_bytes'], 'FILE_TOO_LARGE:'+str(path)
                    add(tar,spec['name']+'/'+path.relative_to(root).as_posix(),path.read_bytes(),
                        installed_path=str(path),kind=spec['kind'])
                    count+=1
                assert count>0,'EMPTY_ROOT:'+spec['name']
            for index,name in enumerate(plan.get('symbol_files',[])):
                path=Path(name);before=digest(path)
                # Write stdout straight to a bounded temporary file rather than
                # accumulating a whole symbol table in the Python heap.
                temporary=output/('symbols-'+str(index)+'.partial')
                with temporary.open('xb') as stream:
                    result=subprocess.run(['readelf','--wide','--dyn-syms',str(path)],
                        stdout=stream,stderr=subprocess.PIPE,timeout=120)
                assert result.returncode==0,'READELF_FAILED:'+str(path)
                assert temporary.stat().st_size<=plan['max_file_bytes'],'SYMBOL_TABLE_TOO_LARGE'
                assert digest(path)==before,'LIBRARY_CHANGED_DURING_CAPTURE'
                add(tar,'symbols/'+str(index)+'-'+path.name+'.txt',temporary.read_bytes(),
                    installed_path=str(path),library_sha256=before,kind='dynamic_symbols')
                temporary.unlink()
        manifest=dict(schema='dcat.framework-extraction.v1',status='S0_CAPTURED',
            image_id=plan['image_id'],repo_digest=plan['repo_digest'],files=records,
            bytes=total,skipped=skipped,archive_sha256=digest(archive),
            plan_sha256=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest(),
            imports_performed=False,devices_used=False,s1=None,s2=None,
            coverage_gaps=plan.get('missing',[]),aliases=plan.get('aliases',[]))
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        return manifest
    except BaseException as error:
        (output/'FAILED.json').write_text(json.dumps(dict(status='FAILED',reason=str(error),
            complete_files=len(records),bytes=total))+'\n',encoding='utf-8')
        raise


def verify(output):
    output=Path(output);manifest=json.loads((output/'manifest.json').read_bytes())
    assert manifest['status']=='S0_CAPTURED' and not (output/'FAILED.json').exists()
    assert digest(output/'sources.tar.gz')==manifest['archive_sha256']
    seen=set()
    with tarfile.open(output/'sources.tar.gz') as tar:
        for member in tar:
            assert member.isfile() and member.name not in seen,'ARCHIVE_TYPE_OR_DUPLICATE'
            assert member.name in manifest['files'],'UNMANIFESTED_FILE'
            data=tar.extractfile(member).read();expected=manifest['files'][member.name]
            assert len(data)==expected['bytes'] and hashlib.sha256(data).hexdigest()==expected['sha256']
            seen.add(member.name)
    assert seen==set(manifest['files']),'ARCHIVE_FILE_SET'
    return dict(status='PC_SHA_VERIFIED',files=len(seen),archive_sha256=manifest['archive_sha256'],
        manifest_sha256=digest(output/'manifest.json'),s1=manifest['s1'],s2=manifest['s2'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('extract','verify'))
    parser.add_argument('output');parser.add_argument('--plan');args=parser.parse_args()
    if args.action=='extract':
        assert args.plan,'PLAN_REQUIRED'
        value=extract(json.loads(Path(args.plan).read_bytes()),args.output)
        print(json.dumps({k:v for k,v in value.items() if k not in ('files','skipped')}))
    else:print(json.dumps(verify(args.output)))


if __name__=='__main__':main()
