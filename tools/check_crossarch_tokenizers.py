"""Read-only model tokenizer checks in existing images, with no devices or network."""
import argparse,concurrent.futures,json,subprocess,sys
from pathlib import Path
from prepare_ca66_v1_no_device import ROOT,IMAGE,remote,sha
from p3_request_originals import validation_files
from p3_model_window import MODELS

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);parser.add_argument('--cases',nargs='+',default=['v2lite-026','v2lite-qwen4','glm-026','glm-qwen4']);args=parser.parse_args()
    assert args.run_id.replace('-','').isalnum()
    assert set(args.cases)<= {'v2lite-026','v2lite-qwen4','glm-026','glm-qwen4'}
    local=ROOT/('.codex-tmp/crossarch-tokenizers-'+args.run_id);local.mkdir(exist_ok=False)
    base='/home/dcat-q38-full-20261201/crossarch-tokenizers-'+args.run_id
    sealed=validation_files(ROOT/'tools');plan=json.loads((ROOT/'tools/p3-crossarchitecture-v3-plan.json').read_bytes())
    old=json.loads((ROOT/'.codex-tmp/contracts-candidates/ca65/no-device-026/launch.json').read_bytes())['command']
    old_image=next(x for x in old if x.startswith('sha256:'))
    overlay=[old[i+1] for i,x in enumerate(old[:-1]) if x=='-v' and '/usr/local/Ascend/' in old[i+1].split(':')[1] and '/driver' not in old[i+1].split(':')[1]]
    remote('import pathlib,shutil;assert shutil.disk_usage("/home").free>=10*1024**3;pathlib.Path('+repr(base)+').mkdir(exist_ok=False)')
    subprocess.run(['scp',str(ROOT/'tools/p3_model_tokenizer.py'),'npu-dual:'+base+'/p3_model_tokenizer.py'],check=True,capture_output=True)
    jobs=[]
    for model in ('v2lite','glm'):
      for image in ('026','qwen4'):
        label=model+'-'+image;p=local/label;p.mkdir();target=base+'/'+label
        if label not in args.cases:continue
        (p/'validation.json').write_text(sealed['validation.json'],encoding='utf-8')
        (p/'rope8k-tokenize-request.json').write_text(sealed['rope8k-tokenize-request.json'],encoding='utf-8')
        (p/'model-selection.json').write_text(json.dumps(dict(model=model,config_sha256=plan['models'][model][image]['config_sha256'])))
        remote('import pathlib;pathlib.Path('+repr(target)+').mkdir(exist_ok=False)')
        for f in p.iterdir():subprocess.run(['scp',str(f),'npu-dual:'+target+'/'+f.name],check=True,capture_output=True)
        hashes={f.name:sha(f) for f in p.iterdir()}
        hashes['../p3_model_tokenizer.py']=sha(ROOT/'tools/p3_model_tokenizer.py')
        code='import pathlib,hashlib;p=pathlib.Path('+repr(target)+');h='+repr(hashes)+'\nfor n,s in h.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==s,n'
        remote(code)
        jobs.append((model,image,label,p,target))
    def check(job):
      model,image,label,p,target=job
      name='dcat-tokenizer-'+label+'-'+args.run_id
      cmd=['docker','run','--runtime','runc','--name',name,'--label','owner=demoncat','--network','none','--cpus','2','--memory','6g','--entrypoint','bash']
      for mount in (base+':/tools:ro',target+':/evidence',MODELS[model][0]+':/model:ro','/dev/null:/etc/ld.so.preload:ro','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro'):
        cmd+=['-v',mount]
      if image=='026':
        for mount in overlay:cmd+=['-v',mount]
      shell='unset LD_PRELOAD; export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/p3-tokenizer-cache TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1; export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}; python -u -P -c '+__import__('shlex').quote("import faulthandler,runpy,sys;faulthandler.dump_traceback_later(30,repeat=True);sys.argv=['/tools/p3_model_tokenizer.py','/model','/evidence'];runpy.run_path(sys.argv[0],run_name='__main__')")
      cmd += [old_image if image=='026' else IMAGE,'-c',shell]
      code='import pathlib,json,subprocess,hashlib,time;p=pathlib.Path('+repr(target)+');cmd='+repr(cmd)+'\n'
      code+="""(p/'launch.json').write_text(json.dumps(dict(command=cmd,devices=[],network='none')))
start=time.monotonic()
try:
 with (p/'check.log').open('wb') as log:r=subprocess.run(cmd,stdout=log,stderr=log,timeout=180)
 result=dict(exit_code=r.returncode,seconds=time.monotonic()-start,timed_out=False)
except subprocess.TimeoutExpired:
 info=json.loads(subprocess.check_output(['docker','inspect',cmd[cmd.index('--name')+1]]))[0]
 assert info['Config']['Labels'].get('owner')=='demoncat' and not info['HostConfig']['Devices']
 stopped=subprocess.run(['docker','stop','-t','5',info['Id']],capture_output=True,text=True,timeout=30)
 result=dict(exit_code=124,seconds=time.monotonic()-start,timed_out=True,stop_exit=stopped.returncode,stop_stdout=stopped.stdout)
(p/'exit.json').write_text(json.dumps(result))
(p/'SHA256SUMS.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir() if f.is_file() and f.name!='SHA256SUMS.json'}))
print(json.dumps(result))"""
      result=json.loads(remote(code))
      subprocess.run(['scp','npu-dual:'+target+'/*',str(p)],check=True,capture_output=True)
      for n,h in json.loads((p/'SHA256SUMS.json').read_bytes()).items():assert sha(p/n)==h,n
      if (p/'model-tokenizer-proof.json').exists():result['tokens']=json.loads((p/'model-tokenizer-proof.json').read_bytes())['count']
      result.update(model=model,image=image,proof_manifest_sha256=sha(p/'SHA256SUMS.json'));print(json.dumps(result),flush=True);return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(check,jobs))
    (local/'summary.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
