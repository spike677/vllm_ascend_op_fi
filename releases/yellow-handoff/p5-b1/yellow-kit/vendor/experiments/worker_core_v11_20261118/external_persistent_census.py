"""Read-only census CLI; installed product owns the census implementation."""
import json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.census import CensusExtension,tensor_format

def main(extension='external_persistent_census.CensusExtension'):
    from product_http_probe import HTTPExecutor
    root=Path('/evidence');server=None
    report=dict(status='STARTED',purpose='READ_ONLY_PERSISTENT_SITE_CENSUS_NOT_ACCEPTANCE')
    try:
        cmd=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance',
            '--host','127.0.0.1','--port','18937','--dtype','bfloat16','--quantization','ascend',
            '--tensor-parallel-size','2','--distributed-executor-backend','mp','--enforce-eager',
            '--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill',
            '--max-num-batched-tokens','1024','--max-model-len','1024','--max-num-seqs','1',
            '--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code',
            '--worker-extension-cls',extension,
            '--limit-mm-per-prompt','{"image":0,"video":0}']
        server=subprocess.Popen(cmd,env=dict(os.environ,VLLM_WORKER_MULTIPROC_METHOD='spawn'),
            stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for unused in range(360):
            if server.poll() is not None:raise RuntimeError('SERVER_START_FAILED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise RuntimeError('SERVER_TIMEOUT')
        report['armed']=ex.collective_rpc('demoncat_persistent_census',args=('start',))
        report['api']=[]
        for prompt in ['Explain why the sky is blue.','Explain how rivers form.']:
            out=ex.post('/v1/completions',dict(model='acceptance',prompt=prompt,temperature=0,max_tokens=4,min_tokens=4,ignore_eos=True,seed=42))
            report['api'].append(dict(id=out['id'],choices=out['choices']))
        report['ranks']=ex.collective_rpc('demoncat_persistent_census',args=('stop',))
        report['status']='CENSUS_COMPLETE_NOT_PRODUCT_ACCEPTANCE'
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc());raise
    finally:
        (root/'persistent_census.json').write_text(json.dumps(report,indent=2)+'\n')
        if server is not None:
            server.terminate()
            try:server.wait(timeout=45)
            except subprocess.TimeoutExpired:server.kill();server.wait(timeout=15)


if __name__=='__main__':main()
