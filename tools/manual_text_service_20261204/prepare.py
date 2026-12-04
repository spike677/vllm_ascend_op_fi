"""Prepare, but never launch, a full-text demo tool overlay on frozen r1."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

R1_ARCHIVE='d7b8b6f6fa8d00158ff7d04d44cf2418d6c666657f568a86e584c78834b039eb'
PREFIX='experiments/q38_a2_full_20261201/'


def build(archive,rows_path,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    raw=Path(archive).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==R1_ARCHIVE, 'FROZEN_R1_ARCHIVE_CHANGED'
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        files={}
        for member in tar:
            assert member.isfile() and not member.name.startswith('/') and '..' not in Path(member.name).parts
            assert member.name not in files
            files[member.name]=tar.extractfile(member).read()
    before=dict(files)
    rows=[r for r in json.loads(Path(rows_path).read_bytes())['rows']
          if r.get('profile')=='text_1024_tokens4' and r.get('mechanism')]
    assert len(rows)==25
    names=list(dict.fromkeys(r['mechanism'] for r in rows))
    assert len(names)==23
    original=files[PREFIX+'b1_reference_plan.py'].decode()
    changed=original.replace("base=['18.api_half','external.row14_int8_token_post']",'base='+repr(names))
    changed=changed.replace("return base+['external.module_input_gain','18.variance_under4']+PERSISTENT_GROWTH if scenario=='normal' else base",'return base')
    assert changed!=original and "PERSISTENT_GROWTH if" not in changed
    files[PREFIX+'b1_reference_plan.py']=changed.encode()
    original=files[PREFIX+'b1_probe.py'].decode()
    needle='native_library=None,native_sha256=None'
    assert original.count(needle)==1
    native_sha=hashlib.sha256(files['native/libdcat_postwrite.so']).hexdigest()
    assert native_sha=='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'
    files[PREFIX+'b1_probe.py']=original.replace(needle,
        "native_library='/source/native/libdcat_postwrite.so',native_sha256="+repr(native_sha)).encode()
    original=files[PREFIX+'b1_demo_controller.py'].decode()
    needle="((18,'18.variance_under4'),(14,'external.row14_int8_token_post'),(7,'external.module_input_gain'))"
    assert original.count(needle)==1
    files[PREFIX+'b1_demo_controller.py']=original.replace(needle,repr(tuple((r['row'],r['mechanism']) for r in rows))).encode()
    original=files[PREFIX+'b1_controller.py'].decode()
    needle="    env=dict(PYTHONPATH="
    assert original.count(needle)==1
    addition="""    # Same-image bytes, read-only at their original CANN paths; no gate bypass.
    mapping=json.loads((source/'b1/manual-cann-runtime.json').read_bytes())
    for item in mapping['files']:
        path=Path(item['host_copy'])
        if path.stat().st_size!=item['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('MANUAL_CANN_COPY_IDENTITY_CHANGED')
        args+=['-v',str(path)+':'+item['path']+':ro']
"""
    files[PREFIX+'b1_controller.py']=original.replace(needle,addition+needle).encode()
    mapping=dict(image_id='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702',files=[])
    for name,size,sha in (
        ('libascendcl.so',329544,'123d67c313f743e5d6f2e856f40c24d5edac376975cf0a7a1019e079b4171480'),
        ('libruntime.so',936424,'7bc2b610dff552df2f114c95701156b4aba43ffcba24e06e3c249e1cf57bbc21')):
        mapping['files'].append(dict(name=name,bytes=size,sha256=sha,
            path='/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/'+name,
            host_copy='/home/dcat-q38-full-20261201/manual-mapped-runtime/'+name))
    files['b1/manual-cann-runtime.json']=(json.dumps(mapping,indent=2)+'\n').encode()
    original=files[PREFIX+'b1_service.py'].decode()
    needle='run_canary=lambda:send(canary),drain=lambda:None'
    assert original.count(needle)==1
    files[PREFIX+'b1_service.py']=original.replace(needle,
        "run_canary=lambda _name=name:send(canary,dict(temperature=.8)) if _name=='external.row24_exponential_noise' else send(canary),drain=lambda:None").encode()
    changed=sorted(name for name in before if files[name]!=before[name])
    expected=sorted(PREFIX+n for n in ('b1_reference_plan.py','b1_probe.py','b1_demo_controller.py','b1_controller.py','b1_service.py'))
    assert changed==expected
    for name in changed:compile(files[name],name,'exec')
    # Every product wheel, Native byte, registration source and runtime file is unchanged.
    old_manifest=json.loads(before['source-manifest.json'])
    manifest={n:dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest()) for n,data in files.items() if n!='source-manifest.json'}
    assert set(manifest)==set(old_manifest)|{'b1/manual-cann-runtime.json'}
    assert all(manifest[n]==old_manifest[n] for n in old_manifest if n not in changed)
    files['source-manifest.json']=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
    target=output/'input.tar.gz'
    with tarfile.open(target,'w:gz') as tar:
        for name,data in files.items():
            info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644;tar.addfile(info,io.BytesIO(data))
    report=dict(status='CPU_PREPARED_NOT_LAUNCHED',rows=rows,changed_tool_files=changed,
        product_and_native_changed=False,unchanged_files=len(old_manifest)-len(changed),
        frozen_r1_archive_sha256=R1_ARCHIVE,archive_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        source_manifest_sha256=hashlib.sha256(files['source-manifest.json']).hexdigest())
    (output/'tool-overlay-review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--archive',required=True);parser.add_argument('--rows',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();build(args.archive,args.rows,args.output)
