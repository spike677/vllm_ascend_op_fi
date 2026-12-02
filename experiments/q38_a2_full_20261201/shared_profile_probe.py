"""Development proof of shared public/persistent service, not final regression.

One API server and one Worker group for 18, 22 and persistent 21, each A/B/B.
No simulated Popen, authority reset, profile replacement, or Runtime migration.
"""
import hashlib,json,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from product_http_probe import HTTPExecutor


def main():
    from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
    from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime import PersistentFaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
    root=Path('/evidence');server=None
    source_sha=hashlib.sha256(Path('/source/source_manifest.json').read_bytes()).hexdigest()
    names=['18.api_half','22.wrong_row','external.row21_param_perturb']
    report=dict(status='STARTED',source_manifest_sha256=source_sha,mechanisms=[],
        scope='DEVELOPMENT_SHARED_SERVICE_ONLY_FINAL_IDENTITY_PENDING')
    def save():(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model',
            '--served-model-name','acceptance','--host','127.0.0.1','--port','18937','--dtype','bfloat16',
            '--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp',
            '--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill',
            '--max-num-batched-tokens','1024','--max-model-len','1024','--max-num-seqs','1','--block-size','128',
            '--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code',
            '--worker-extension-cls','shared_profile_control.SharedProfileExtension',
            '--limit-mm-per-prompt','{"image":0,"video":0}']
        server=subprocess.Popen(command,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for unused in range(420):
            if server.poll() is not None:raise RuntimeError('SHARED_PROFILE_SERVER_EXITED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise RuntimeError('SHARED_PROFILE_SERVER_START_TIMEOUT')
        def suite(action,**options):return ex.collective_rpc('suite_control',args=(action,options))
        def boot(action,**options):return ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,options))
        def persistent(action,options=None):return ex.collective_rpc('demoncat_persistent_example',args=(action,options or {}))
        report['initialization']=suite('initialize');save()
        state=dict(pending=0,uncertain=0)
        def send(prompt,sampling=None):
            settings=dict(temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True)
            if sampling is not None:settings.update(sampling,return_token_ids=True,return_tokens_as_token_ids=True)
            state['pending']+=1
            try:return ex.post('/v1/completions',dict(model='acceptance',prompt=prompt,**settings))
            except BaseException:state['uncertain']+=1;raise
            finally:state['pending']-=1
        canary='Explain briefly why the sky appears blue.'
        boot('capture_start');send(canary);captured=boot('capture_stop')
        if len(captured)!=2 or [r['tokens'] for r in captured[0]]!=[r['tokens'] for r in captured[1]]:
            raise ValueError('SHARED_PROFILE_REAL_CANARY_RANK_MISMATCH')
        ex.collective_rpc('demoncat_persistent_census',args=('start',));send(canary)
        censuses=ex.collective_rpc('demoncat_persistent_census',args=('stop',))
        (root/'persistent_census.json').write_text(json.dumps(censuses,indent=2)+'\n')
        report['configuration']=suite('configure',mechanisms=names,censuses=censuses,
            canary_tokens=captured[0][0]['tokens'],native_library=None,native_sha256=None);save()
        actual=report['configuration'][0]['deployment'];worker_group=None
        for mechanism in names:
            item=dict(mechanism=mechanism,selection=suite('select',mechanism=mechanism));report['mechanisms'].append(item);save()
            is_persistent=mechanism.startswith('external.')
            if is_persistent:
                gate=PersistentIngress(validate_request=lambda request:None if request=={'tokens':4} else 'SUITE_REQUEST_OUTSIDE_RANGE',
                    drain_backend=lambda **unused:dict(inflight=state['pending']+state['uncertain'],
                        pending_submissions=state['pending'],aborts_completed=state['uncertain']==0))
                def canary_run():
                    persistent('canary_start');send(canary);return persistent('canary_end')
                def create():return PersistentProductClient(ex,PersistentFaultConfig('external','row21_param_perturb'),
                    operator='v2-example',ingress=gate,run_canary=canary_run,canary_request={'tokens':4},
                    control_boundary=lambda owner,snapshot:persistent('boundary',dict(owner=owner,snapshot=snapshot)),timeout=120)
            else:
                number,variant=mechanism.split('.',1)
                def create():return ProductClient(ex,FaultConfig(int(number),variant),profile=mechanism,
                    operator='product-acceptance',run_canary=lambda:send(canary),drain=lambda:None,timeout=120)
            negative=create();item['negative_attach']=negative.attach()
            item['missing_permit']=product_control_reply(negative.enable)
            if item['missing_permit']['exit_code']!=4:raise ValueError('SHARED_PROFILE_MISSING_PERMIT_NOT_REJECTED')
            item['negative_audit']=suite('audit')
            current=negative.members
            if worker_group is None:worker_group=current
            if current!=worker_group:raise ValueError('SHARED_PROFILE_ACTUAL_WORKERS_CHANGED')
            item['worker_group']=current;save()
            boot('permit',mechanisms=[mechanism],attempt='shared-profile-'+mechanism,source_manifest_sha256=source_sha)
            if is_persistent:
                from tools.effect_persistent_runner import collect
                item['effect']=collect(create=create,rpc=persistent,send=send,actual=actual,
                    source_sha=source_sha,root=root,variant='row21_param_perturb')
            else:
                from tools.effect_text_runner import run
                item['effect']=run(ex,create,boot,mechanism=mechanism,actual=actual,source_sha=source_sha,root=root)
            item['remove_permit']=boot('remove_permit');item['final_audit']=suite('audit')
            if item['effect']['status']!='PASSED':raise ValueError('SHARED_PROFILE_EFFECT_REVIEW_FAILED')
            item['status']='DEVELOPMENT_THREE_CYCLE_PASSED';save()
        report['persistent_observer_cleanup']=persistent('finish')
        report['status']='SHARED_SERVICE_THREE_MECHANISMS_COMPLETE_PENDING_INDEPENDENT_REVIEW';save()
    except BaseException:report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if server is not None:
            server.terminate()
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:server.kill();server.wait()


if __name__=='__main__':main()
