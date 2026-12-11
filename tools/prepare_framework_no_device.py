"""Run S1/S2 on an already-present pinned image; no pull, devices or cleanup."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
from prepare_ca66_v1_no_device import ROOT,remote


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('attempt');a=p.parse_args()
    assert re.fullmatch('[a-zA-Z0-9.-]+',a.tag) and re.fullmatch('[a-z0-9-]+',a.attempt)
    meta=json.loads((ROOT/'.codex-tmp/framework-image-metadata'/(a.tag+'-20261211')/'summary.json').read_bytes())
    image,digest=meta['config_id'],meta['arm64_manifest_digest'];key=a.tag+'-'+digest.split(':')[1][:12]
    local=ROOT/'.codex-tmp/framework-checks'/key/a.attempt;local.mkdir(parents=True,exist_ok=False)
    product=Path('D:/DemonCATPFI/worktrees/p3-daily-20261210/demoncatpfi')
    revision=subprocess.check_output(['git','-c','core.bare=false','rev-parse','HEAD'],cwd=product,text=True).strip()
    native=product/'fault_injection/native_adapters/postwrite'
    files={}
    for file in sorted(native.iterdir()):
        if file.suffix not in ('.cpp','.h'):continue
        expected=subprocess.check_output(['git','-c','core.bare=false','show',revision+':'+file.relative_to(product).as_posix()],cwd=product)
        assert expected==file.read_bytes(),'UNCOMMITTED_NATIVE_SOURCE:'+file.name
        files['source/'+file.name]=file
    files.update({n:ROOT/'tools'/n for n in ('framework_no_device_probe.py','build_native_regions.py')})
    hashes={n:sha(f) for n,f in files.items()}
    (local/'inputs.json').write_text(json.dumps(dict(source_commit=revision,files=hashes),indent=2))
    with tarfile.open(local/'input.tar.gz','w:gz') as tar:
        for n,f in files.items():tar.add(f,arcname=n)
        tar.add(local/'inputs.json',arcname='inputs.json')
    base='/home/dcat-q38-full-20261201/framework-images/'+key+'/'+a.attempt
    code='import pathlib,subprocess,json,shutil\nassert shutil.disk_usage("/home").free>=15*1024**3\n'
    code+='r=json.loads(subprocess.check_output(["docker","image","inspect",'+repr(image)+']))[0]\n'
    code+='assert r["Id"]=='+repr(image)+' and any(d.endswith("@"+'+repr(digest)+') for d in r["RepoDigests"])\n'
    code+='p=pathlib.Path('+repr(base)+');p.mkdir(parents=True,exist_ok=False)\n'
    code+='(p/"image-identity.json").write_text(json.dumps({k:r[k] for k in ("Id","RepoDigests","Config","Architecture")},indent=2))\n'
    remote(code)
    subprocess.run(['scp',str(local/'input.tar.gz'),'npu-dual:'+base+'/input.tar.gz'],check=True,capture_output=True)
    name='dcat-framework-check-'+digest.split(':')[1][:12]+'-'+a.attempt
    shell='export PYTHONPATH="/work${PYTHONPATH:+:$PYTHONPATH}"; export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"; exec python -B -P /work/framework_no_device_probe.py run /output /work/source'
    cmd=['docker','run','--runtime','runc','--name',name,'--network','none','--cpus','2','--memory','6g',
         '-e','PYTHONDONTWRITEBYTECODE=1','-v','/dev/null:/etc/ld.so.preload:ro',
         '-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','-v',base+':/work:ro',
         '-v',base+'/results:/results','--entrypoint','bash',image,'-c',shell.replace('/output','/results/output')]
    code='import pathlib,subprocess,hashlib,json,tarfile,time\np=pathlib.Path('+repr(base)+')\n'
    code+='assert hashlib.sha256((p/"input.tar.gz").read_bytes()).hexdigest()=='+repr(sha(local/'input.tar.gz'))+'\n'
    code+='tarfile.open(p/"input.tar.gz").extractall(p,filter="data")\n'
    code+='for n,h in json.loads((p/"inputs.json").read_bytes())["files"].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n\n'
    code+='(p/"results").mkdir();cmd='+repr(cmd)+'\n'
    code+='(p/"launch.json").write_text(json.dumps(dict(command=cmd,devices=[],network="none",image_pulled=False),indent=2))\n'
    code+='start=time.monotonic()\nwith (p/"run.log").open("wb") as log:\n'
    code+=' try:r=subprocess.run(cmd,stdout=log,stderr=log,timeout=1200);exit_code=r.returncode\n'
    code+=' except subprocess.TimeoutExpired:subprocess.run(["docker","stop","-t","10",'+repr(name)+'],stdout=log,stderr=log);exit_code=124\n'
    code+='(p/"run-result.json").write_text(json.dumps(dict(exit_code=exit_code,seconds=time.monotonic()-start)))\n'
    code+='inspection=json.loads(subprocess.check_output(["docker","inspect",'+repr(name)+']))[0]\n'
    code+='(p/"isolation.json").write_text(json.dumps(dict(devices=inspection["HostConfig"]["Devices"],running=inspection["State"]["Running"],runtime=inspection["HostConfig"]["Runtime"])))\n'
    code+='archive=p/"pc-transfer.tar.gz"\nwith tarfile.open(archive,"w:gz") as t:\n'
    code+=' for n in ("results","inputs.json","image-identity.json","launch.json","run-result.json","isolation.json","run.log"):t.add(p/n,arcname=n)\n'
    code+='print(json.dumps(dict(path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),exit_code=exit_code)))\n'
    transfer=json.loads(remote(code));(local/'transfer.json').write_text(json.dumps(transfer,indent=2))
    target=Path('D:/CodexArchives/framework-images')/key/a.attempt;target.mkdir(exist_ok=False)
    archive=target/'pc-transfer.tar.gz'
    subprocess.run(['scp','npu-dual:'+transfer['path'],str(archive)],check=True,capture_output=True)
    assert sha(archive)==transfer['sha256']
    with tarfile.open(archive) as tar:tar.extractall(target,filter='data')
    output=target/'results/output'
    for n,h in json.loads((output/'SHA256SUMS.json').read_bytes()).items():assert sha(output/n)==h,n
    result=json.loads((output/'result.json').read_bytes())
    result.update(image_id=image,repo_digest=digest,pc_directory=str(target),transfer_sha256=transfer['sha256'])
    receipt=ROOT/'docs/v1.1-20261206/entry-audit-20261207/plan-v1.4-proposal-20261211'/(key+'-'+a.attempt+'.json')
    receipt.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
