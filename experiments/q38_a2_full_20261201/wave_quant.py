"""One real model/Worker group, two owners per reviewed A.quant candidate.

Acceptance-only bootstrap; no production registration is granted by this probe.
"""
import hashlib,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from row38_product import RowsExtension
from product_http_probe import HTTPExecutor

VARIANTS=('quant_result_saturation','row37_rounding_trunc')


def job_case():return os.environ.get('DCAT_JOB_CASE','').removeprefix('effect_')


def record_site(site, family, variant):
    if site.fault and site.events and not getattr(site,'evidence_written',False):
        import torch.distributed as dist
        record=dict(rank=dist.get_rank(),owner=site.region_leases.owner,
            variant=variant,events=site.events,sites=site.sites,
            forward_calls=site.forward_calls,uncovered=site.uncovered,
            resources_zero=site.region_leases.count()==0 and not site.pending)
        target=Path('/evidence')/(family+'-'+variant+'-rank'+str(dist.get_rank())+'.jsonl')
        with target.open('a') as f:f.write(json.dumps(record)+'\n')
        site.evidence_written=True


def evidence_site(model, runner, *, fault, region_leases, variant, scale_multiplier=1.0):
    from fault_injection.sites.activation_quant import ActivationQuantSite
    class EvidenceSite(ActivationQuantSite):
        def close(self):
            super().close()
            record_site(self,'quant',self.variant)
    return EvidenceSite(model,runner,fault=fault,region_leases=region_leases,
        variant=variant,scale_multiplier=scale_multiplier)


def saturation_evidence(model,runner,*,fault,region_leases):
    return evidence_site(model,runner,fault=fault,region_leases=region_leases,
        variant='saturation',scale_multiplier=.5)


def trunc_evidence(model,runner,*,fault,region_leases):
    return evidence_site(model,runner,fault=fault,region_leases=region_leases,variant='rounding_trunc')


def vision_evidence(model,runner,*,fault,region_leases):
    from fault_injection.sites.conv_precision import ConvPrecisionSite
    class EvidenceSite(ConvPrecisionSite):
        def close(self):
            super().close();record_site(self,'vision',self.variant)
    return EvidenceSite(model,runner,fault=fault,region_leases=region_leases,variant='compute_fp16')


def reverse_evidence(model,runner,*,fault,region_leases):
    from fault_injection.sites.reverse_matmul import ReverseHeadSite
    class EvidenceSite(ReverseHeadSite):
        def close(self):
            super().close();record_site(self,'reverse','splitk4_bf16')
    return EvidenceSite(model,runner,fault=fault,region_leases=region_leases)


def input_evidence(model,runner,*,fault,region_leases):
    from fault_injection.sites.module_input import PairedModuleInputSite
    class EvidenceSite(PairedModuleInputSite):
        def close(self):
            super().close();record_site(self,'module','input_gain')
    return EvidenceSite(model,runner,fault=fault,region_leases=region_leases)


def mlp_evidence(model,runner,*,fault,region_leases):
    from fault_injection.sites.mlp_output import MlpOutputRowsSite
    class EvidenceSite(MlpOutputRowsSite):
        def close(self):
            super().close();record_site(self,'module','mlp_rows')
    return EvidenceSite(model,runner,fault=fault,region_leases=region_leases)


def vision_gain_evidence(model,runner,*,fault,region_leases):
    from fault_injection.sites.conv_output import ExternalVisionGainSite
    from fault_injection.effect_summary import numeric_change
    from fault_injection.sites.mla28 import fingerprint
    class EvidenceSite(ExternalVisionGainSite):
        def replacement(self,value,producer,event):
            result=super().replacement(value,producer,event)
            event.update(paired_output=numeric_change(value.detach().cpu(),result.detach().cpu()),
                producer_output_sha256=fingerprint(value),output_gain=.75)
            return result
        def close(self):
            super().close();record_site(self,'vision','output_gain')
    return EvidenceSite(model,runner,fault=fault,region_leases=region_leases)


def sampler_evidence(model,runner,*,fault,region_leases):
    from demoncat.runtime.vllm_ascend.worker_extension.external_sampling import ExponentialNoiseSite
    class EvidenceSite(ExponentialNoiseSite):
        def close(self):
            super().close();record_site(self,'sampler','odd_noise_x2')
    return EvidenceSite(model,runner,fault=fault,region_leases=region_leases)


def approved_site(model,runner,*,fault,region_leases,variant):
    from fault_injection.sites.approved_quant import ApprovedQuantSite
    class EvidenceSite(ApprovedQuantSite):
        def leased_input(self,name,x):
            private=super().leased_input(name,x)
            if self.fault and self.variant=='act_fn_output_fp16_round':
                from tools.fp16_roundtrip_evidence import summarize
                self.inputs[id(private)]['roundtrip_diagnostic']=summarize(x,private)
            return private
        def qmm(self,c,q,w,ws,kwargs):
            diagnostic=self.inputs.get(id(c['x']),{}).get('roundtrip_diagnostic')
            previous=len(self.events)
            result=super().qmm(c,q,w,ws,kwargs)
            if diagnostic is not None and len(self.events)>previous:
                self.events[-1]['roundtrip_diagnostic']=diagnostic
            return result
        def close(self):
            super().close();record_site(self,'approved',self.variant)
    return EvidenceSite(model,runner,fault=fault,region_leases=region_leases,variant=variant)


def act3_evidence(model,runner,*,fault,region_leases):
    return approved_site(model,runner,fault=fault,region_leases=region_leases,variant='act_fn_output_fp16_round')


def act3_mantissa_evidence(model,runner,*,fault,region_leases):
    return approved_site(model,runner,fault=fault,region_leases=region_leases,variant='act_fn_output_mantissa3_round')


def scale10_evidence(model,runner,*,fault,region_leases):
    return approved_site(model,runner,fault=fault,region_leases=region_leases,variant='qmm_pertoken_scale_gain')


def requant11_evidence(model,runner,*,fault,region_leases):
    return approved_site(model,runner,fault=fault,region_leases=region_leases,variant='faulty_requant_half')


def input32_evidence(model,runner,*,fault,region_leases):
    from fault_injection.sites.conv_precision import ConvPrecisionSite
    class EvidenceSite(ConvPrecisionSite):
        def close(self):
            super().close();record_site(self,'vision',self.variant)
    return EvidenceSite(model,runner,fault=fault,region_leases=region_leases,variant='input_e4m3range')


def mechanism_name(variant):
    from demoncat.runtime.vllm_ascend.worker_extension.approved_external_names import canonical_name
    return canonical_name(variant if variant.startswith('20.') else 'external.'+variant)


def variants():
    if job_case()=='wave_approved_act':
        return [('row3_gate_fp16_round',act3_evidence,'model')]
    if job_case()=='wave_approved_requant':
        return [('row11_faulty_requant',requant11_evidence,'model')]
    if job_case()=='wave_approved_scale':
        return [('quant_argument_rowscale',scale10_evidence,'model')]
    if job_case()=='wave_approved_quant':
        return [('row3_gate_fp16_round',act3_evidence,'model'),('quant_argument_rowscale',scale10_evidence,'model'),('row11_faulty_requant',requant11_evidence,'model')]
    if job_case()=='wave_approved_vision':
        return [('conv3d_input_cast',input32_evidence,'vision')]
    if job_case()=='wave_conv20':
        from demoncat.runtime.vllm_ascend.worker_extension.conv20_binding import VARIANTS,make_site
        return [(name,make_site,'vision') for name in VARIANTS]
    if job_case()=='wave_vision':
        return [('conv3d_compute_downcast',vision_evidence,'vision')]
    if job_case()=='wave_reverse':
        return [('row19_bf16_reverse_splitk',reverse_evidence,'model')]
    if job_case()=='wave_module':
        return [('module_input_gain',input_evidence,'model'),('row19_bf16_reverse_splitk',reverse_evidence,'model')]
    if job_case()=='wave_outputs':
        return [('mlp_output_rows',mlp_evidence,'model'),('row19_bf16_reverse_splitk',reverse_evidence,'model')]
    if job_case()=='wave_visual_more':
        return [('conv3d_internal_recompute',vision_evidence,'vision'),('conv3d_output_gain',vision_gain_evidence,'vision')]
    if job_case()=='wave_sampling':
        return [('row24_exponential_noise',sampler_evidence,'sampler')]
    return [(VARIANTS[0],saturation_evidence,'model'),(VARIANTS[1],trunc_evidence,'model')]


class QuantExtension(RowsExtension):
    def quant_control(self,action,options):
        if action=='trace_start' and job_case() in ('wave_module','wave_outputs','wave_reverse'):
            from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
            heads=[m for m in self.model_runner.model.modules() if isinstance(m,ParallelLMHead)]
            assert len(heads)==1
            token=heads[0].shard_indices.org_vocab_start_index
            assert type(token) is int and token>=0
            options=dict(options,extra_token_ids=[token])
        if action!='configure':return self.rows_control(action,options)
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for,configure_deployment_acceptance
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
        from demoncat.runtime.vllm_ascend.worker_extension.product_binding import configure_product_profiles
        from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalSite,register_external_site,factory_sha256
        authority=authority_for(self) or configure_deployment_acceptance(self,source='BLUE_COMBINATION',authorize_operator=lambda p,a:p=='product-acceptance')
        profiles={};registrations=[]
        for variant,factory,stage in variants():
            name=mechanism_name(variant)
            spec=ExternalSite(name,factory,factory_sha256(factory),observe_deployment(self,self.model_runner.model),stage=stage)
            if not name.startswith('20.'):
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
    visual=job_case() in ('wave_vision','wave_visual_more','wave_conv20','wave_approved_vision')
    sampling=job_case()=='wave_sampling'
    def save():
        # In-progress state lives only here; each final receipt is copied and
        # sealed by the collector after this process exits.
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance','--host','127.0.0.1','--port','18937','--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp','--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill','--max-num-batched-tokens','1024','--max-model-len','1024','--max-num-seqs','1','--block-size','128','--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code','--worker-extension-cls','wave_quant.QuantExtension','--limit-mm-per-prompt','{"image":0,"video":0}']
        if visual:
            command[-1]='{"image":1,"video":0}'
            command+=['--mm-processor-cache-gb','0','--mm-encoder-tp-mode','weights','--mm-processor-kwargs','{"min_pixels":4096,"max_pixels":16384}']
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
        image_url=None
        if visual:
            import io,base64
            from fault_injection.vision_input import deterministic_image
            image,identity=deterministic_image();buf=io.BytesIO();image.save(buf,format='PNG')
            image_url='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
            report['visual_input']=identity
            prompt='Describe the colors and geometric pattern in this image.'
            canary='Describe this image briefly.'
        def infer(text,*,greedy=False):
            start=time.monotonic()
            common=dict(model='acceptance',temperature=.8 if sampling and not greedy else 0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True)
            if visual:
                r=ex.post('/v1/chat/completions',dict(common,logprobs=True,top_logprobs=20,messages=[dict(role='user',content=[dict(type='image_url',image_url={'url':image_url}),dict(type='text',text=text)])]))
            else:r=ex.post('/v1/completions',dict(common,prompt=text,logprobs=20))
            return dict(seconds=time.monotonic()-start,choices=r['choices'])
        def traced(phase):
            rpc('trace_start',phase=phase);value=infer(prompt);value['trace']=rpc('trace_stop');save();return value
        boot('capture_start');infer(canary);captures=boot('capture_stop')
        assert captures[0][0]['tokens']==captures[1][0]['tokens']
        report['configuration']=rpc('configure',canary_tokens=captures[0][0]['tokens']);save()
        workers=None
        for variant,_,_ in variants():
            mechanism=mechanism_name(variant)
            item=dict(mechanism=mechanism,scopes=[]);report['mechanisms'].append(item)
            from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
            config=FaultConfig(20,variant.split('.',1)[1]) if variant.startswith('20.') else ExternalFaultConfig('external',variant)
            def client():return ProductClient(ex,config,profile=mechanism,operator='product-acceptance',run_canary=lambda:infer(canary),drain=lambda:None,timeout=180)
            census=client();item['capabilities']=census.capabilities()
            digests={r.get('registration_sha256') for r in item['capabilities']}
            assert len(digests)==1 and all(isinstance(h,str) and len(h)==64 for h in digests),'ACCEPTANCE_SESSION_DIGEST_REQUIRED'
            assert all(r['mode']=='PRODUCT_ACCEPTANCE_ONLY' and not r['product_qualified'] and r.get('admission_record_sha256') is None for r in item['capabilities'])
            if report.get('session_deployment_sha256'):assert report['session_deployment_sha256'] in digests,'CROSS_MECHANISM_SESSION_DIGEST_CHANGED'
            report['session_deployment_sha256']=next(iter(digests))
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
                if mechanism.startswith('20.'):
                    for request in scope['status']['requests']:
                        for rank in request['ranks']:
                            effect=rank['conv_precision_effect']
                            side=dict(rank=rank['rank'],owner=scope['owner'],events=effect['calls'],sites=effect['sites'],
                                forward_calls=effect['forward_calls'],uncovered=effect['uncovered'],resources_zero=rank['resources']==dict(leases=0,hooks=0,inflight=0))
                            with (root/('vision-'+mechanism+'-rank'+str(rank['rank'])+'.jsonl')).open('a') as f:f.write(json.dumps(side)+'\n')

                if sampling:
                    scope['greedy_negative']=infer(prompt,greedy=True)
                    scope['greedy_status']=c.status();save()
                scope['disable']=c.disable();scope['detach']=c.detach();scope['remove_permit']=boot('remove_permit');save()
                scope['off']=traced('off');scope['health']=traced('health')
                scope['recovery_exact']=scope['normal']['trace']==scope['off']['trace']==scope['health']['trace']
                def fixed(r):return [{str(v['token_id']):v['logprob'] for v in step[0]['fixed_token_logprobs']} for step in r['logits']]
                scope['probability_changes']=[dict(rank=n['rank'],positions=compare_logprob_positions(fixed(n),fixed(f))) for n,f in zip(scope['normal']['trace'],scope['fault']['trace'])]
                scope['audit']=boot('audit');save()
                assert scope['recovery_exact'],'QUANT_FULL_RECOVERY_NOT_EXACT'
                assert all(r['leases']==r['owners']==r['bindings']==r['wrappers']==0 for r in scope['audit'])
                if not sampling:
                    scope['effect_observed']=all(any(p['probability_values_changed'] for p in r['positions']) for r in scope['probability_changes'])
                    if job_case() not in ('wave_approved_quant','wave_approved_act'):
                        assert scope['effect_observed'],'QUANT_FINAL_PROBABILITY_UNCHANGED'
                    save()
            if mechanism=='10.qmm_pertoken_scale_gain' and all(s.get('effect_observed') for s in item['scopes']):
                from dcat_smoke import run as dcat_run
                boot('permit',mechanisms=[mechanism],attempt='dcat-external',source_manifest_sha256=source_sha)
                item['dcat_smoke']=dcat_run(root/'dcat-external',client(),lambda:infer(prompt),lambda:boot('audit'))
                boot('remove_permit')
            item['status']='TWO_OWNERS_EFFECT_NOT_OBSERVED' if any(s.get('effect_observed') is False for s in item['scopes']) else 'TWO_OWNERS_PENDING_REVIEW';save()
            if os.environ.get('DCAT_JOB_CASE','').startswith('effect_'):
                if visual:from tools.effect_visual_runner import run as effect_run
                else:from tools.effect_text_runner import run as effect_run
                boot('permit',mechanisms=[mechanism],attempt='three-cycle-effect',source_manifest_sha256=source_sha)
                actual=item['scopes'][-1]['disable']['cleanup']['unregister'][0]['response']['provider_state']['deployment_acceptance_use']['actual']
                item['effect_raw']=effect_run(ex,client,boot,mechanism=mechanism,actual=actual,source_sha=source_sha,root=root,
                    **({'sampler':sampling} if not visual else {}))
                boot('remove_permit');save()
        report['status']='COMPLETE_PENDING_REVIEW';save()
    except BaseException:
        report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if server is not None:
            server.terminate()
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:server.kill();server.wait()


if __name__=='__main__':main()
