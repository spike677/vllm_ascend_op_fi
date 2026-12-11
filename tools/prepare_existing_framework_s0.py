"""Capture an already-present official image; never pull or delete an image."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
from prepare_ca66_v1_no_device import remote,ROOT
from framework_image_extract import verify


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('capture','collect'))
    parser.add_argument('tag');parser.add_argument('attempt');args=parser.parse_args()
    assert args.tag in ('v0.26.0rc1','v0.26.0rc1-a3','v0.30.0.post2','v0.30.0.post2-a3')
    assert re.fullmatch('[a-z0-9-]+',args.attempt)
    metadata=json.loads((ROOT/'.codex-tmp/framework-image-metadata'/(args.tag+'-20261211')/'summary.json').read_bytes())
    image=metadata['config_id'];digest=metadata['arm64_manifest_digest']
    key=args.tag+'-'+digest.split(':')[1][:12]
    base='/home/dcat-q38-full-20261201/framework-images/'+key+'/'+args.attempt
    if args.action=='capture':
        hashes={name:sha(ROOT/'tools'/name) for name in ('framework_image_extract.py','discover_framework_extract.py')}
        pre='import pathlib,subprocess,json,shutil\n'
        pre+='assert shutil.disk_usage("/home").free>=15*1024**3\n'
        pre+='row=json.loads(subprocess.check_output(["docker","image","inspect",'+repr(image)+']))[0]\n'
        pre+='assert row["Id"]=='+repr(image)+' and any(x.endswith("@"+'+repr(digest)+') for x in row["RepoDigests"])\n'
        pre+='p=pathlib.Path('+repr(base)+');p.mkdir(parents=True,exist_ok=False);(p/"output").mkdir()\n'
        pre+='(p/"image-identity.json").write_text(json.dumps({k:row.get(k) for k in ("Id","RepoDigests","Architecture","Os","Size","Config")},indent=2))\n'
        remote(pre)
        for name in hashes:subprocess.run(['scp',str(ROOT/'tools'/name),'npu-dual:'+base+'/'+name],check=True,capture_output=True)
        name='dcat-framework-'+digest.split(':')[1][:12]+'-'+args.attempt
        command=['docker','run','--runtime','runc','--name',name,'--network','none','--read-only',
            '--cpus','1','--memory','2g','--tmpfs','/tmp:rw,size=64m','-e','PYTHONDONTWRITEBYTECODE=1',
            '-v','/dev/null:/etc/ld.so.preload:ro','-v',base+':/capture:ro','-v',base+'/output:/output',
            '--entrypoint','bash',image,'-c','set -e; export PYTHONPATH="/capture${PYTHONPATH:+:$PYTHONPATH}"; python -B -P /capture/discover_framework_extract.py '+image+' '+digest+
            ' /output/plan.json; python -B -P /capture/framework_image_extract.py extract /output/capture --plan /output/plan.json']
        code='import pathlib,subprocess,json,hashlib,time\np=pathlib.Path('+repr(base)+');cmd='+repr(command)+';hashes='+repr(hashes)+'\n'
        code+='for n,h in hashes.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n\n'
        code+='(p/"tool-sha.json").write_text(json.dumps(hashes,indent=2))\n'
        code+='(p/"launch.json").write_text(json.dumps(dict(command=cmd,devices=[],network="none",image_pulled=False),indent=2))\n'
        code+='start=time.monotonic()\nr=subprocess.run(cmd,capture_output=True,text=True,timeout=600)\n'
        code+='(p/"extract.log").write_text(r.stdout+r.stderr)\n'
        code+='result=dict(exit_code=r.returncode,elapsed_seconds=time.monotonic()-start,tail=(r.stdout+r.stderr)[-1800:])\n'
        code+='(p/"result.json").write_text(json.dumps(result,indent=2));print(json.dumps(result))\n'
        print(remote(code))
    else:
        code='import pathlib,json,tarfile,hashlib\np=pathlib.Path('+repr(base)+')\n'
        code+='assert json.loads((p/"result.json").read_bytes())["exit_code"]==0\n'
        code+='archive=p/"pc-transfer.tar.gz"\n'
        code+='if not archive.exists():\n with tarfile.open(archive,"w:gz") as t:\n'
        code+='  for name in ("output","tool-sha.json","image-identity.json","launch.json","result.json","extract.log"):t.add(p/name,arcname=name)\n'
        code+='print(json.dumps(dict(path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest())))\n'
        transfer=json.loads(remote(code))
        target=Path('D:/CodexArchives/framework-images')/key/args.attempt
        target.mkdir(parents=True,exist_ok=False)
        archive=target/'pc-transfer.tar.gz'
        subprocess.run(['scp','npu-dual:'+transfer['path'],str(archive)],check=True,capture_output=True)
        assert sha(archive)==transfer['sha256'],'TRANSFER_SHA'
        with tarfile.open(archive) as t:t.extractall(target,filter='data')
        result=verify(target/'output/capture')
        result.update(image_id=image,repo_digest=digest,pc_directory=str(target),transfer_sha256=transfer['sha256'],
            image_deleted=False,remote_originals_retained=True)
        (target/'pc-verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        receipt=ROOT/'docs/v1.1-20261206/entry-audit-20261207/plan-v1.4-proposal-20261211'/(key+'-'+args.attempt+'-pc.json')
        receipt.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result))


if __name__=='__main__':main()
