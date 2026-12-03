"""Real HTTP product acceptance for row6; never a production bootstrap."""
import hashlib,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from product_http_probe import AcceptanceExtension,HTTPExecutor

MECHANISM='external.row6_rope_clip4096'

def validate_short_negative(record):
    if record['normal']['choices']!=record['fault']['choices']:
        raise ValueError('ROW6_SHORT_REQUEST_CHANGED')
    requests=record['status'].get('requests',[])
    if len(requests)!=1:raise ValueError('ROW6_SHORT_NEGATIVE_REQUEST_REQUIRED')
    ranks=requests[0].get('ranks',[])
    if sorted(r.get('rank',-1) for r in ranks)!=[0,1]:
        raise ValueError('ROW6_SHORT_NEGATIVE_TWO_RANKS_REQUIRED')
    for rank in ranks:
        counts=rank.get('coverage',{});sites=rank.get('sites',[])
        # Product OBSERVED means real calls occurred, not that any were eligible.
        # The per-site reason is the evidence for this variant's 4096 boundary.
        if (rank.get('status')!='OBSERVED' or rank.get('reasons')!=[]
                or type(counts.get('observed')) is not int or counts['observed']<=0
                or any(type(counts.get(k)) is not int or counts[k]!=0 for k in
                    ('eligible','attempted','applied','changed','consumed','restored','failed'))
                or len(sites)!=counts['observed']
                or any(s.get('eligible') is not False or s.get('reason')!='POSITIONS_WITHIN_4096_UNCHANGED'
                    or s.get('changed')!=0 or s.get('changed_elements')!=0
                    or s.get('consumed') is not False or s.get('restored') is not False for s in sites)):
            raise ValueError('ROW6_SHORT_NEGATIVE_NOT_PROVEN')
    if any(record.get('disable',{}).get('recovery',{}).get(k) is not True for k in
            ('bytes_restored','resources_zero','canary_exact','restored')):
        raise ValueError('ROW6_SHORT_NEGATIVE_RECOVERY_UNPROVEN')
    return True

class ClipExtension(AcceptanceExtension):
    def rows_control(self,action,options):
        import torch
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import configure_deployment_acceptance,authority_for
        if action=='actual_deployment':
            if options:raise ValueError('ACTUAL_DEPLOYMENT_NO_OPTIONS')
            from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
            return dict(rank=self.rank,deployment=observe_deployment(self,self.model_runner.model))
        if action=='configure':
            from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalSite,register_external_site,factory_sha256
            from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
            from demoncat.runtime.vllm_ascend.worker_extension.product_binding import configure_product_profiles
            from fault_injection.sites.rope6_clip import Rope6ClipSite
            authority=authority_for(self) or configure_deployment_acceptance(self,source='BLUE_COMBINATION',authorize_operator=lambda p,a:p=='product-acceptance')
            if os.environ.get('DCAT_FORMAL_REGISTRY_SHA'):
                from formal_probe import install
                install(self,authority)
            spec=ExternalSite(MECHANISM,Rope6ClipSite,factory_sha256(Rope6ClipSite),observe_deployment(self,self.model_runner.model),max_generation_tokens=4)
            result=register_external_site(self,spec,authority=authority,operator='product-acceptance')
            configure_product_profiles(self,profiles={MECHANISM:dict(mechanism=MECHANISM,mode='PRODUCT_REGISTERED' if os.environ.get('DCAT_FORMAL_REGISTRY_SHA') else 'PRODUCT_ACCEPTANCE_ONLY',canary_prompts=[options['canary_tokens']])},authority=authority,operator='product-acceptance')
            return dict(result,pid=os.getpid(),rank=self.rank)
        if action=='trace_start':
            from fault_injection.sites.mla28 import fingerprint
            assert not hasattr(self,'_row_trace_hooks')
            self._row_trace={'hidden':[],'logits':[]}
            self._row_trace_phase=options['phase']
            if self._row_trace_phase=='normal':self._row_reference_ids=[]
            def observe(kind):
                def hook(mod,args,output):
                    values=[output] if torch.is_tensor(output) else list(output) if isinstance(output,(list,tuple)) else []
                    records=[]
                    for x in values:
                        if not torch.is_tensor(x):continue
                        record=dict(shape=list(x.shape),dtype=str(x.dtype),sha256=fingerprint(x),finite=bool(torch.isfinite(x).all().item()))
                        if kind=='logits':
                            assert x.ndim==2 and x.shape[0]==1,'ROW6_LOGITS_REQUEST_ROW_UNPROVEN'
                            logits=x.detach().float().cpu()[0]
                            if self._row_trace_phase=='normal':
                                ids=torch.topk(logits,20).indices.tolist();self._row_reference_ids.append(ids)
                            else:ids=self._row_reference_ids[len(self._row_trace[kind])]
                            lp=torch.log_softmax(logits,dim=-1)
                            record['fixed_token_logprobs']=[dict(token_id=i,logprob=float(lp[i]),probability=float(lp[i].exp())) for i in ids]
                            record['probability_source']='FULL_OBSERVED_LOGITS_CPU_FP32_LOG_SOFTMAX_BASELINE_TOP20_IDS'
                        records.append(record)
                    self._row_trace[kind].append(records)
                return hook
            model=self.model_runner.model
            from vllm.model_executor.layers.logits_processor import LogitsProcessor
            processors=[(n,m) for n,m in model.named_modules() if isinstance(m,LogitsProcessor)]
            assert len(processors)==1,repr([(n,type(m).__name__) for n,m in processors])
            self._row_trace_hooks=[model.register_forward_hook(observe('hidden')),processors[0][1].register_forward_hook(observe('logits'))]
            return dict(rank=self.rank,pid=os.getpid(),logits_site=processors[0][0])
        if action=='trace_stop':
            for h in self._row_trace_hooks:h.remove()
            del self._row_trace_hooks
            result=dict(self._row_trace,rank=self.rank,pid=os.getpid());del self._row_trace
            return result
        if action=='site_negatives':
            from fault_injection.sites.rope6_clip import Rope6ClipSite
            results={}
            for name,kw in [('unknown_threshold',dict(threshold=512)),('invalid_threshold_type',dict(threshold=True))]:
                try:Rope6ClipSite(self.model_runner.model,self.model_runner,fault=True,region_leases=None,**kw)
                except RuntimeError as e:results[name]=str(e)
                else:raise AssertionError(name)
            return dict(results,rank=self.rank,pid=os.getpid())
        raise ValueError('ROWS_ACTION_UNKNOWN')


def main():
    from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalFaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
    from fault_injection.engines.collective_quant_error import compare_logprob_positions
    root=Path('/evidence');report=dict(status='STARTED',mechanism=MECHANISM,scopes=[]);server=None;service_capture=None
    frozen=Path('/source/implementation_manifest.json').is_file()
    def save(): (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        cmd=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance','--host','127.0.0.1','--port','18937','--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp','--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill','--max-num-batched-tokens','8192','--max-model-len','8192','--max-num-seqs','1','--block-size','128','--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code','--worker-extension-cls','row6_product.ClipExtension','--limit-mm-per-prompt','{"image":0,"video":0}']
        server=subprocess.Popen(cmd,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for unused in range(360):
            if server.poll() is not None:raise RuntimeError('ROW6_SERVER_START_FAILED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise RuntimeError('ROW6_SERVER_TIMEOUT')
        def rpc(action,**options):return ex.collective_rpc('rows_control',args=(action,options))
        def boot(action,**options):return ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,options))
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained('/model',trust_remote_code=True)
        prompt=tokenizer.encode('Read these numbers: '+', '.join(str(x) for x in range(1,2000)))[:4608]
        assert len(prompt)==4608
        short_prompt=prompt[:512]
        report['request_range']=dict(prompt_tokens=4608,threshold=4096,short_negative_tokens=512,max_context=8192)
        canary='Explain briefly why the sky appears blue.'
        def inference(text,max_tokens=4):
            start=time.monotonic();r=ex.post('/v1/completions',dict(model='acceptance',prompt=text,temperature=0,seed=42,max_tokens=max_tokens,min_tokens=max_tokens,ignore_eos=True,logprobs=20))
            return dict(seconds=time.monotonic()-start,choices=r['choices'])
        def traced(phase):
            rpc('trace_start',phase=phase);r=inference(prompt);r['trace']=rpc('trace_stop');save();return r
        boot('capture_start');inference(canary,4);captures=boot('capture_stop')
        assert captures[0][0]['tokens']==captures[1][0]['tokens']
        report['registration']=rpc('configure',canary_tokens=captures[0][0]['tokens'])
        report['site_negatives']=rpc('site_negatives')
        source_sha=hashlib.sha256(Path('/source/source_manifest.json').read_bytes()).hexdigest()
        report['source_manifest_sha256']=source_sha
        def client():return ProductClient(ex,ExternalFaultConfig('external','row6_rope_clip4096'),profile=MECHANISM,operator='product-acceptance',run_canary=lambda:inference(canary,4),drain=lambda:None,timeout=120)
        if os.environ.get('DCAT_JOB_CASE')=='entry_rope8k':
            from entry_census import census
            report['entry_census']=census(ex,root,'text_8192_tokens4',{MECHANISM:client},
                lambda:ex.collective_rpc('entry_census_audit'))
            report['status']='ENTRY_CENSUS_COMPLETE';save();return
        if os.environ.get('DCAT_FORMAL_REGISTRY_SHA'):
            report['formal_negatives']=boot('formal_negatives')
            report['formal_before']=boot('formal_audit')
        else:
            denied=client();denied.attach();report['missing_permit']=product_control_reply(denied.enable)
            assert report['missing_permit']['exit_code']==4,report['missing_permit']
        report['after_negative']=boot('audit');save()
        for index in range(0 if frozen else 2):
            scope={'owner_index':index};report['scopes'].append(scope);save()
            scope['warmup']=[]
            for unused in range(6):
                result=traced('normal');scope['warmup'].append(result)
                if len(scope['warmup'])>=2 and scope['warmup'][-1]['trace']==scope['warmup'][-2]['trace'] and all(v['finite'] for r in result['trace'] for key in ('hidden','logits') for step in r[key] for v in step):break
            else:raise RuntimeError('ROW6_BASELINE_UNSTABLE')
            scope['normal']=scope['warmup'][-1]
            scope['short_normal']=inference(short_prompt)
            boot('permit',mechanisms=[MECHANISM],attempt='row6-'+str(index),source_manifest_sha256=source_sha)
            c=client();scope['attach']=c.attach();scope['members']=c.members;scope['owner']=c.clients[0].owner;scope['capabilities']=c.capabilities();scope['enable']=c.enable();save()
            scope['short_fault']=inference(short_prompt)
            scope['short_negative_exact']=scope['short_normal']['choices']==scope['short_fault']['choices']
            assert scope['short_negative_exact'],'ROW6_SHORT_REQUEST_CHANGED'
            scope['fault']=traced('fault');scope['status']=c.status();save()
            scope['disable']=c.disable();scope['detach']=c.detach();scope['cleanup']=boot('remove_permit');save()
            scope['off']=traced('off');scope['health']=traced('health')
            scope['recovery_exact']=scope['normal']['trace']==scope['off']['trace']==scope['health']['trace']
            a=scope['normal']['choices'][0]['logprobs']['top_logprobs'];b=scope['fault']['choices'][0]['logprobs']['top_logprobs']
            scope['probability_changes']=compare_logprob_positions(a,b)
            scope['api_probability_changes']=scope['probability_changes']
            def fixed(trace):return [{str(v['token_id']):v['logprob'] for v in step[0]['fixed_token_logprobs']} for step in trace['logits']]
            scope['fixed_token_changes_by_rank']=[dict(rank=n['rank'],positions=compare_logprob_positions(fixed(n),fixed(f))) for n,f in zip(scope['normal']['trace'],scope['fault']['trace'])]
            scope['probability_changes']=scope['fixed_token_changes_by_rank'][0]['positions']
            scope['first_token_logits_changed']=all(n['logits'][0][0]['sha256']!=f['logits'][0][0]['sha256'] for n,f in zip(scope['normal']['trace'],scope['fault']['trace']))
            scope['audit']=boot('audit')
            assert scope['recovery_exact'],'ROW6_FULL_RECOVERY_NOT_EXACT'
            assert scope['first_token_logits_changed'],'ROW6_FIRST_TOKEN_LOGITS_UNCHANGED'
            assert all(r['leases']==r['owners']==r['bindings']==r['wrappers']==0 for r in scope['audit']),scope['audit']
            save()
        if os.environ.get('DCAT_EFFECT_RAW')=='1':
            if not os.environ.get('DCAT_FORMAL_REGISTRY_SHA'):boot('permit',mechanisms=[MECHANISM],attempt='effect-rope6',source_manifest_sha256=source_sha)
            from tools.effect_text_runner import run as effect_run
            from tools.effect_long_questions import rope8k
            if frozen:
                from frozen_snapshot import verify_source
                from tools.effect_service_session import ServiceCapture
                from tools.effect_text_runner import send
                from demoncat.runtime.vllm_ascend.worker_extension.host import HostAdapter
                observations=rpc('actual_deployment');report['actual_deployment_by_rank']=observations
                common=lambda r:{k:v for k,v in r['deployment'].items() if k!='hardware_logical_device'}
                if (sorted(r['rank'] for r in observations)!=[0,1] or common(observations[0])!=common(observations[1])
                        or len({r['deployment'].get('hardware_logical_device') for r in observations})!=2
                        or any(r['deployment'].get('hardware_logical_device') is None for r in observations)):
                    raise ValueError('ROW6_ACTUAL_DEPLOYMENT_RANK_MISMATCH')
                actual=observations[0]['deployment'];identities=verify_source('/source');report.update(identities)
                report.update(profile='text_8192_tokens4',configured_mechanisms=[MECHANISM])
                short_normal=inference(short_prompt);negative=client();negative.attach();negative.enable()
                try:short_fault=inference(short_prompt);short_status=negative.status()
                finally:short_disable=negative.disable();negative.detach()
                report['short_negative']=dict(normal=short_normal,fault=short_fault,status=short_status,disable=short_disable)
                validate_short_negative(report['short_negative'])
                q=rope8k(tokenizer);sampling=dict(temperature=0,seed=42,logprobs=5,max_tokens=4)
                members=sorted([r['worker'] for r in HostAdapter(ex,timeout=120).discover_workers()],key=lambda r:r['rank'])
                service_capture=ServiceCapture(boot,root=root,identities=identities,worker_identity=members,
                    profile='text_8192_tokens4',cross_process_only=os.environ.get('DCAT_JOB_CASE','').startswith('cross_'))
                from tools.effect_8k_scoring import policy
                report['api_prompt_scoring']=policy()
                report['service_baseline']=service_capture.prepare([dict(questions=q,sampling=sampling,
                    sender=lambda prompts,sampling:send(ex,prompts,sampling),max_context=8192,
                    prompt_sender=None,api_prompt_scoring=policy())])
            else:actual=report['scopes'][-1]['disable']['cleanup']['unregister'][0]['response']['provider_state']['deployment_acceptance_use']['actual']
            report['effect_consistency']=effect_run(ex,client,boot,mechanism=client().config.mechanism,
                actual=actual,source_sha=source_sha,root=root,questions=rope8k(tokenizer),
                api_prompt_policy=policy() if frozen else None)
            report['effect_cleanup']=boot('formal_audit' if os.environ.get('DCAT_FORMAL_REGISTRY_SHA') else 'remove_permit');save()
            if service_capture is not None:
                report['service_closing']=service_capture.close();report['effect_consistency']=report['service_closing']['results'][0];save()
                if not service_capture.cross and report['effect_consistency']['status']!='PASSED':
                    raise ValueError('FROZEN_ROW6_CONSISTENCY_NOT_PASSED')
        report['status']='ROW6_CROSS_PROCESS_SINGLE_CYCLE_PENDING_PAIR' if frozen and service_capture.cross else 'ROW6_TWO_OWNERS_COMPLETE_4096_THRESHOLD_8K_DEPLOYMENT'
        report['qualification_granted']=False;save()
    except BaseException:report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if service_capture is not None:
            try:report['service_cache_cleanup']=service_capture.abort();save()
            except Exception as error:report['service_cache_cleanup_error']=repr(error);save()
        if server is not None:
            server.terminate()
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:server.kill();server.wait()

if __name__=='__main__':main()
