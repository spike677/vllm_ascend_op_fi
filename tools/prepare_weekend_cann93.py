"""Idle-only CANN S2 on pinned, already-present images; no image deletion."""
import hashlib,json,pathlib,subprocess,tarfile
from prepare_ca66_v1_no_device import ROOT,IMAGE,remote

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def main(version="93"):
    assert version in ("93","921","921-a5")
    image=IMAGE if version=="93" else "sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c"
    toolkit="9.3.0.P253" if version=="93" else "9.2.1"
    key="cann"+version
    if version=="921-a5":
        from weekend_lab.image_stage import identity
        target=identity('a5')
        image=target['config_id']
        assert target['arm64_manifest_digest']=='sha256:a163eeea83b58f0ceb35a7db17680af06941a54fbb4905ea0640ad46322d4226'
        version="921"
    local=ROOT/f'.codex-tmp/weekend-{key}-s2-r1';local.mkdir(exist_ok=False)
    product=pathlib.Path('D:/DemonCATPFI/worktrees/p3-daily-20261210/demoncatpfi')
    git=['git','--work-tree=.','-c','core.bare=false'];revision=subprocess.check_output(git+['rev-parse','HEAD'],cwd=product,text=True).strip()
    sources={}
    for p in (product/'fault_injection/native_adapters/postwrite').iterdir():
        if p.suffix in ('.cpp','.h'):sources['src/postwrite/'+p.name]=p
    sources['src/hccl_quant.cpp']=product/'fault_injection/b3/hccl_quant.cpp'
    for name,p in sources.items():
        expected=subprocess.check_output(git+['show',revision+':'+p.relative_to(product).as_posix()],cwd=product)
        assert p.read_bytes()==expected,'UNCOMMITTED_NATIVE_SOURCE'
    sources['probe.py']=ROOT/'tools/weekend_cann93_probe.py'
    if key=='cann921-a5':
        sources['a5_ops.py']=ROOT/'tools/weekend_lab/a5_ops.py'
    hashes={n:sha(p) for n,p in sources.items()}
    (local/'inputs.json').write_text(json.dumps(dict(commit=revision,files=hashes),indent=2))
    with tarfile.open(local/'input.tar.gz','w:gz') as t:
        for n,p in sources.items():t.add(p,arcname=n)
        t.add(local/'inputs.json',arcname='inputs.json')
    base=f'/home/dcat-q38-full-20261201/weekend-20261211/{key}-s2-r1'
    code="import pathlib,subprocess,json,shutil\nassert shutil.disk_usage('/home').free>=15*1024**3\n"
    code+="assert not subprocess.check_output(['docker','ps','--filter','label=owner=demoncat','--format','{{.Names}}']).strip(),'ACTIVE_DEVICE_WINDOW'\n"
    code+="assert not any(x.startswith('dcat-') for x in subprocess.check_output(['docker','ps','--format','{{.Names}}']).decode().splitlines()),'ACTIVE_NAMED_WINDOW'\n"
    code+='image=json.loads(subprocess.check_output(["docker","image","inspect",'+repr(image)+']))[0]\n'
    code+='assert image["Id"]=='+repr(image)+' and image["Architecture"]=="arm64"\n'
    if key=='cann921-a5':
        code+='assert any(d.endswith("@"+'+repr(target['arm64_manifest_digest'])+') for d in image["RepoDigests"])\n'
    code+='p=pathlib.Path('+repr(base)+');p.mkdir(exist_ok=False);(p/"image.json").write_text(json.dumps({k:image[k] for k in ("Id","RepoDigests","Architecture")},indent=2))\n'
    remote(code)
    subprocess.run(['scp',str(local/'input.tar.gz'),'npu-dual:'+base+'/input.tar.gz'],check=True,capture_output=True)
    shell='export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.3.0.P253; export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.3.0.P253/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}; exec python -I /work/probe.py'
    shell=shell.replace("9.3.0.P253",toolkit).replace("exec python -I /work/probe.py","exec python -I /work/probe.py "+version)
    if key=='cann921-a5':
        shell=shell.replace("exec python -I","TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -B -P /work/a5_ops.py && exec python -I")
    name=f'dcat-weekend-{key}-s2-r1'
    cmd=['docker','run','--runtime','runc','--name',name,'--label','owner=demoncat','--network','none','--cpus','2','--memory','6g','-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','-v',base+'/input:/work:ro','-v',base+'/output:/output','--entrypoint','bash',image,'-c',shell]
    code='import pathlib,subprocess,json,hashlib,tarfile,time\np=pathlib.Path('+repr(base)+')\n'
    code+='assert hashlib.sha256((p/"input.tar.gz").read_bytes()).hexdigest()=='+repr(sha(local/'input.tar.gz'))+'\n'
    code+='(p/"input").mkdir();(p/"output").mkdir();tarfile.open(p/"input.tar.gz").extractall(p/"input",filter="data")\n'
    code+='for n,h in json.loads((p/"input/inputs.json").read_bytes())["files"].items():assert hashlib.sha256((p/"input"/n).read_bytes()).hexdigest()==h,n\n'
    code+='cmd='+repr(cmd)+'\n(p/"launch.json").write_text(json.dumps(cmd,indent=2));start=time.monotonic()\n'
    code+='with (p/"run.log").open("wb") as log:\n'
    code+=' try:exit_code=subprocess.run(cmd,stdout=log,stderr=log,timeout=1200).returncode\n'
    code+=' except subprocess.TimeoutExpired:subprocess.run(["docker","stop","-t","10",'+repr(name)+'],stdout=log,stderr=log);exit_code=124\n'
    code+='inspection=json.loads(subprocess.check_output(["docker","inspect",'+repr(name)+']))[0]\n'
    code+='(p/"run-result.json").write_text(json.dumps(dict(exit_code=exit_code,seconds=time.monotonic()-start,devices=inspection["HostConfig"]["Devices"],running=inspection["State"]["Running"])))\n'
    code+='hashes={str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in p.rglob("*") if f.is_file()};(p/"SHA256SUMS.json").write_text(json.dumps(hashes,indent=2))\n'
    code+='archive=p.with_suffix(".tar.gz")\nwith tarfile.open(archive,"w:gz") as t:t.add(p,arcname=p.name)\nprint(json.dumps(dict(path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),exit_code=exit_code)))'
    receipt=json.loads(remote(code));(local/'transfer.json').write_text(json.dumps(receipt,indent=2))
    archive=local/'originals.tar.gz';subprocess.run(['scp','npu-dual:'+receipt['path'],str(archive)],check=True,capture_output=True);assert sha(archive)==receipt['sha256']
    with tarfile.open(archive) as t:t.extractall(local/'originals',filter='data')
    root=local/f'originals/{key}-s2-r1'
    for n,h in json.loads((root/'SHA256SUMS.json').read_bytes()).items():assert sha(root/n)==h,n
    result=json.loads((root/'output/build/build.json').read_bytes());result.update(pc_verified=True,archive_sha256=receipt['sha256'],image_id=image,remote_directory=base,source_commit=revision,existing_image_deleted=False)
    if key=='cann921-a5':
        result['symbol_probe']=json.loads((root/'output/symbols.json').read_bytes())
    out=ROOT/f'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211/{key}-s2.json';out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result.get(k) for k in ('status','error','toolkit','seconds','artifacts','pc_verified','archive_sha256')}))

    assert result['status']=='COMPILE_AND_NO_DEVICE_CHECK_PASSED'
if __name__=='__main__':
    import sys
    main(*sys.argv[1:])
