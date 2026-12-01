"""One real model/Worker group, two owners per reviewed A.quant candidate.

Acceptance-only bootstrap; no production registration is granted by this probe.
"""
import hashlib,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from row38_product import RowsExtension
from product_http_probe import HTTPExecutor

VARIANTS=('quant_result_saturation','row37_rounding_trunc')


class QuantExtension(RowsExtension):
    def quant_control(self,action,options):
        if action!='configure':return self.rows_control(action,options)
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for,configure_deployment_acceptance
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
        from demoncat.runtime.vllm_ascend.worker_extension.product_binding import configure_product_profiles
        from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalSite,register_external_site,factory_sha256
        from fault_injection.sites.activation_quant import saturation_half_scale,rounding_trunc
        authority=authority_for(self) or configure_deployment_acceptance(self,source='BLUE_COMBINATION',authorize_operator=lambda p,a:p=='product-acceptance')
        profiles={};registrations=[]
        for variant,factory in zip(VARIANTS,(saturation_half_scale,rounding_trunc)):
            name='external.'+variant
            spec=ExternalSite(name,factory,factory_sha256(factory),observe_deployment(self,self.model_runner.model))
            registrations.append(register_external_site(self,spec,authority=authority,operator='product-acceptance'))
            profiles[name]=dict(mechanism=name,mode='PRODUCT_ACCEPTANCE_ONLY',canary_prompts=[options['canary_tokens']])
        configure_product_profiles(self,profiles=profiles,authority=authority,operator='product-acceptance')
        return dict(rank=self.rank,pid=os.getpid(),registrations=registrations)


def main():
    from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalFaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
    from fault_injection.engines.collective_quant_error import compare_logprob_positions
    root=Path('/evidence');report=dict(status='STARTED',mechanisms=[],scope='A2_Qwen3.8_0.26_TP2_ACCEPTANCE_ONLY');server=None
    source_sha=hashlib.sha256(Path('/source/source_manifest.json').read_bytes()).hexdigest()
    report['source_manifest_sha256']=source_sha
    def save():
        # In-progress state lives only here; each final receipt is copied and
        # sealed by the collector after this process exits.
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance','--host','127.0.0.1','--port','18937','--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp','--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill','--max-num-batched-tokens','1024','--max-model-len','1024','--max-num-seqs','1','--block-size','128','--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code','--worker-extension-cls','wave_quant.QuantExtension','--limit-mm-per-prompt','{"image":0,"video":0}']
        server=subprocess.Popen(command,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for _ in range(420):
            if server.poll() is not None:raise RuntimeError('QUANT_SERVER_START_FAILED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise RuntimeError('QUANT_SERVER_START_TIMEOUT')
        def rpc(action,**kw):return ex.collective_rpc('quant_control',args=(action,kw))
        def boot(action,**kw):return ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,kw))
        prompt='Read these numbers: '+', '.join(str(i) for i in range(1,90))+'. Explain why adding two even numbers gives an even number.'
        canary='Explain briefly why the sky appears blue.'
        def infer(text):
            start=time.monotonic()
            r=ex.post('/v1/completions',dict(model='acceptance',prompt=text,temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True,logprobs=20))
            return dict(seconds=time.monotonic()-start,choices=r['choices'])
        def traced(phase):
            rpc('trace_start',phase=phase);value=infer(prompt);value['trace']=rpc('trace_stop');save();return value
        boot('capture_start');infer(canary);captures=boot('capture_stop')
        assert captures[0][0]['tokens']==captures[1][0]['tokens']
        report['configuration']=rpc('configure',canary_tokens=captures[0][0]['tokens']);save()
        workers=None
        for variant in VARIANTS:
            mechanism='external.'+variant
            item=dict(mechanism=mechanism,scopes=[]);report['mechanisms'].append(item)
            def client():return ProductClient(ex,ExternalFaultConfig('external',variant),profile=mechanism,operator='product-acceptance',run_canary=lambda:infer(canary),drain=lambda:None,timeout=180)
            denied=client();denied.attach();item['missing_permit']=product_control_reply(denied.enable)
            assert item['missing_permit']['exit_code']==4,item['missing_permit']
            item['negative_audit']=boot('audit');save()
            assert all(r['leases']==r['owners']==r['bindings']==r['wrappers']==0 for r in item['negative_audit'])
            for index in range(2):
                scope=dict(owner_index=index,warmup=[]);item['scopes'].append(scope);save()
                for _ in range(6):
                    result=traced('normal');scope['warmup'].append(result)
                    finite=all(v['finite'] for r in result['trace'] for key in ('hidden','logits') for step in r[key] for v in step)
                    if len(scope['warmup'])>=2 and finite and scope['warmup'][-1]['trace']==scope['warmup'][-2]['trace']:break
                else:raise RuntimeError('QUANT_BASELINE_UNSTABLE')
                scope['normal']=scope['warmup'][-1]
                boot('permit',mechanisms=[mechanism],attempt=variant+'-'+str(index),source_manifest_sha256=source_sha)
                c=client();scope['attach']=c.attach();scope['members']=c.members;scope['owner']=c.clients[0].owner
                if workers is None:workers=c.members
                assert workers==c.members,'WORKER_GROUP_CHANGED'
                scope['enable']=c.enable();save()
                scope['fault']=traced('fault');scope['status']=c.status();save()
                scope['disable']=c.disable();scope['detach']=c.detach();scope['remove_permit']=boot('remove_permit');save()
                scope['off']=traced('off');scope['health']=traced('health')
                scope['recovery_exact']=scope['normal']['trace']==scope['off']['trace']==scope['health']['trace']
                def fixed(r):return [{str(v['token_id']):v['logprob'] for v in step[0]['fixed_token_logprobs']} for step in r['logits']]
                scope['probability_changes']=[dict(rank=n['rank'],positions=compare_logprob_positions(fixed(n),fixed(f))) for n,f in zip(scope['normal']['trace'],scope['fault']['trace'])]
                scope['audit']=boot('audit');save()
                assert scope['recovery_exact'],'QUANT_FULL_RECOVERY_NOT_EXACT'
                assert all(r['leases']==r['owners']==r['bindings']==r['wrappers']==0 for r in scope['audit'])
                assert all(any(p['probability_values_changed'] for p in r['positions']) for r in scope['probability_changes']),'QUANT_FINAL_PROBABILITY_UNCHANGED'
            item['status']='TWO_OWNERS_PENDING_REVIEW';save()
        report['status']='COMPLETE_PENDING_REVIEW';save()
    except BaseException:
        report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if server is not None:
            server.terminate()
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:server.kill();server.wait()


if __name__=='__main__':main()
