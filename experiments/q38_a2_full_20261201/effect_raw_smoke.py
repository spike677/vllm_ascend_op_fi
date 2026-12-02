"""Real Qwen test for the scalar observer, B8 mapping and reference forcing.

No fault is installed here: the mandatory no-injection control must be exact
before this tool is used to assess any mechanism.
"""
import hashlib,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from product_http_probe import HTTPExecutor


def main():
    root=Path('/evidence');server=None;ex=None;installed=False
    report=dict(status='STARTED',qualification_granted=False,fault_injected=False)
    report['source_manifest_sha256']=hashlib.sha256(Path('/source/source_manifest.json').read_bytes()).hexdigest()
    def save():(root/'effect-raw-smoke.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        args=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance','--host','127.0.0.1','--port','18937','--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp','--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill','--max-num-batched-tokens','8192','--max-model-len','1024','--max-num-seqs','8','--block-size','128','--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code','--worker-extension-cls','product_http_probe.AcceptanceExtension','--limit-mm-per-prompt','{"image":0,"video":0}']
        server=subprocess.Popen(args,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for _ in range(420):
            if server.poll() is not None:raise RuntimeError('EFFECT_SMOKE_SERVER_EXIT')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise RuntimeError('EFFECT_SMOKE_SERVER_TIMEOUT')
        def rpc(action,**options):return ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,options))
        prompts=['List the even numbers between 1 and '+str(12+i*2)+'. Reply with numbers only.' for i in range(8)]
        payload=dict(model='acceptance',prompt=prompts,temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True,return_token_ids=True)
        # Explicit bounded warmup; no collected run is substituted for this.
        report['warmup']=[ex.post('/v1/completions',payload) for _ in range(2)]
        report['installation']=rpc('effect_raw_install',owner='observer-no-injection-control');installed=True
        report['phases']=[]
        for phase,forced in [('baseline',False),('repeat1',False),('repeat2',False),('reference_decode',True)]:
            rpc('effect_raw_begin',phase=phase,teacher_forcing=forced)
            reply=ex.post('/v1/completions',payload)
            rows=rpc('effect_raw_end')
            report['phases'].append(dict(name=phase,api=reply,workers=rows));save()
        report['workers']=rpc('effect_raw_close');installed=False
        from tools.effect_raw import teacher_forcing_request,prompt_nll
        report['prompt_logprobs_checks']=[]
        reference_worker=report['workers'][0]
        forced=next(p for p in reference_worker['phases'] if p['phase']=='reference_decode')
        for logical,reference in reference_worker['references'].items():
            request=teacher_forcing_request(reference['prompt_token_ids'],reference['token_ids'],max_context=1024)
            response=ex.post('/v1/completions',request)
            score=prompt_nll(response['choices'][0],reference['prompt_token_ids'],reference['token_ids'])
            worker_rows=sorted((r for r in forced['logits'] if r['logical_request']==logical),key=lambda r:r['position'])
            score['worker_nll']=[r['statistics']['base_nll'] for r in worker_rows]
            score['api_minus_worker_nll']=[a['nll']-b for a,b in zip(score['positions'],score['worker_nll'])]
            report['prompt_logprobs_checks'].append(dict(logical_request=logical,**score));save()
        if {w['rank'] for w in report['workers']}!={0,1}:raise RuntimeError('EFFECT_SMOKE_RANKS_MISSING')
        for w in report['workers']:
            if len(w['references'])!=8 or w['retained_tensor_bytes']!=0:raise RuntimeError('EFFECT_SMOKE_B8_OR_RESOURCES')
            for phase in w['phases']:
                if len(phase['logits'])!=32 or len(phase['samples'])!=32:raise RuntimeError('EFFECT_SMOKE_POSITIONS_MISSING')
                for row in phase['logits']:
                    stat=row.get('statistics')
                    if stat and (stat['base_sha256']!=stat['fault_sha256'] or stat['same_prefix'] is not True):
                        raise RuntimeError('EFFECT_SMOKE_BASELINE_NOT_EXACT')
        report['status']='PASSED';save()
    except BaseException:
        report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if installed and ex:
            try:ex.collective_rpc('demoncat_acceptance_bootstrap',args=('effect_raw_close',{}))
            except Exception:pass
        if server:
            server.terminate()
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:server.kill();server.wait()


if __name__=='__main__':main()
