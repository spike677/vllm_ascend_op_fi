"""Row14/40 acceptance host, using the existing persistent product facade."""
import hashlib,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from external_kv_product_probe import KVProductExtension
from row38_product import RowsExtension

ROW14_VARIANTS=[f'row14_{fmt}_{gran}_{scale}' for scale in ['post','pre_saturating'] for fmt in ['int8','fp8'] for gran in ['token','head']]
ROW40_VARIANTS=['row40_in_block','row40_cross_block']

class KVRowsExtension(KVProductExtension):
    def rows_control(self,action,options):
        if action=='completion_proof':
            import torch
            torch.npu.current_stream().synchronize()
            from kv_effect_evidence import completion_snapshot
            return completion_snapshot(self,options['owner'])
        result=RowsExtension.rows_control(self,action,options)
        if action=='trace_stop' and getattr(self,'_v2_example_mechanism','').startswith('external.row40_'):
            from kv_effect_evidence import json_observation
            result=json_observation(result)
        return result
    def demoncat_persistent_example(self,action,options):
        if action=='select_variant':
            runtime=self._demoncat_worker_fault_runtime
            assert not runtime._leases and not runtime._tenants,'KV_VARIANT_SWITCH_REQUIRES_DETACHED_WORKERS'
            assert options['variant'] in self._blue_kv_variants,'KV_VARIANT_NOT_CONFIGURED'
            self._v2_example_mechanism='external.'+options['variant']
            return dict(rank=self.rank,pid=os.getpid(),mechanism=self._v2_example_mechanism)
        if action=='site_negatives':
            from kv_rows_provider import Row14Provider
            from kv_misdirect_provider import Row40Provider
            provider=Row40Provider if self._v2_example_mechanism.startswith('external.row40_') else Row14Provider
            known='external.row40_in_block' if provider is Row40Provider else 'external.row14_int8_token_post'
            unknown='external.row40_unknown' if provider is Row40Provider else 'external.row14_unknown'
            from fault_injection.engines.kv_quant_loss import slot_intervals
            result=dict(rank=self.rank,pid=os.getpid());model=self.model_runner.model
            for label,variant in [('unknown_mode',unknown),('wrong_layer',known)]:
                saved=self._v2_weight_example_context
                try:
                    if label=='wrong_layer':self._v2_weight_example_context=dict(saved,census=dict(full_attention_modules=['not.a.real.attention']))
                    provider(self,model,{},mechanism=variant,region_kind='persistent_kv')
                except (RuntimeError,ValueError) as error:result[label]=str(error)
                else:raise RuntimeError('KV_NEGATIVE_NOT_REJECTED:'+label)
                finally:self._v2_weight_example_context=saved
            try:slot_intervals([128],128,2,{0})
            except ValueError as error:result['unowned_page']=str(error)
            else:raise RuntimeError('KV_UNOWNED_PAGE_NOT_REJECTED')
            return result
        if action!='configure':return super().demoncat_persistent_example(action,options)
        import torch
        from kv_rows_provider import Row14Provider
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import configure_deployment_acceptance
        from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime import install_persistent_runtime,register_persistent_site,PersistentSite
        from demoncat.runtime.vllm_ascend.worker_extension.external_provider import factory_sha256
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
        from fault_injection.sites.mla28 import fingerprint
        model=self.model_runner.model
        authority=configure_deployment_acceptance(self,source='BLUE_COMBINATION',authorize_operator=lambda p,a:p=='v2-example')
        self._v2_example_boundary=dict(dedicated_instance=True,accepting=False,inflight=0)
        census=dict(full_attention_modules=[n for n,m in model.named_modules() if type(getattr(m,'impl',None)).__name__=='AscendAttentionBackendImpl'])
        assert len(census['full_attention_modules'])==16
        self._v2_weight_example_context=dict(census=census,boundary=lambda:dict(self._v2_example_boundary))
        install_persistent_runtime(self,authority=authority,operator='v2-example')
        actual=observe_deployment(self,model);assert actual['tp']==2 and actual['eager'] and actual['max_num_seqs']==1
        from kv_misdirect_provider import Row40Provider
        self._blue_kv_variants=options['variants']
        assert self._blue_kv_variants and all(v in ROW14_VARIANTS+ROW40_VARIANTS for v in self._blue_kv_variants),'KV_VARIANT_UNREVIEWED'
        for v in self._blue_kv_variants:
            provider=Row40Provider if v.startswith('row40_') else Row14Provider
            register_persistent_site(self,PersistentSite('external.'+v,'persistent_kv',provider,factory_sha256(provider),actual),authority=authority,operator='v2-example')
        self._v2_example_mechanism='external.'+self._blue_kv_variants[0]
        # Use the inherited four-step hidden/logits canary, as for weights.
        # The old KV-only hidden hook did not initialize the inherited selector.
        self._v2_full_trace=True
        self._v2_canary_rows=[]
        self._v2_canary_hook=None
        return dict(rank=self.rank,pid=os.getpid(),deployment=actual,mechanism=self._v2_example_mechanism,census=census)


def main():
    from product_http_probe import HTTPExecutor
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
    from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime import PersistentFaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
    from fault_injection.engines.collective_quant_error import compare_logprob_positions
    root=Path(os.environ.get('BLUE_EVIDENCE_ROOT','/evidence'));root.mkdir(parents=True,exist_ok=True)
    variant=os.environ.get('BLUE_KV_VARIANT','row14_int8_token_post')
    variants=ROW14_VARIANTS if variant=='row14_suite' else ROW40_VARIANTS if variant=='row40_suite' else [variant]
    aggregate=dict(status='STARTED',reports={});report=dict(status='STARTED',variant=variant,scopes=[]);server=None
    def save():
        if len(variants)>1:
            aggregate['reports'][variant]=report;aggregate['active_variant']=variant
            (root/'report.json').write_text(json.dumps(aggregate,indent=2)+'\n')
        else:(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        cmd=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance','--host','127.0.0.1','--port','18937','--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp','--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill','--max-num-batched-tokens','1024','--max-model-len','1024','--max-num-seqs','1','--block-size','128','--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code','--worker-extension-cls','kv_rows_product.KVRowsExtension','--limit-mm-per-prompt','{"image":0,"video":0}']
        server=subprocess.Popen(cmd,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for unused in range(360):
            if server.poll() is not None:raise RuntimeError('KV_SERVER_START_FAILED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise RuntimeError('KV_SERVER_READY_TIMEOUT')
        def rpc(action,options=None):return ex.collective_rpc('demoncat_persistent_example',args=(action,options or {}))
        def trace(action,**options):return ex.collective_rpc('rows_control',args=(action,options))
        prompt='Read these numbers: '+', '.join(str(x) for x in range(1,90))+'. Explain why adding two even numbers gives an even number.'
        canary_prompt='Explain briefly why the sky appears blue.'
        submissions=dict(pending=0,uncertain=0,completed=[])
        def send(text,tokens,sampling=None):
            submissions['pending']+=1;start=time.monotonic()
            try:
                payload=dict(model='acceptance',prompt=text,temperature=0,seed=42,max_tokens=tokens,min_tokens=tokens,ignore_eos=True,logprobs=20)
                if sampling is not None:
                    payload.pop('logprobs');payload.update(sampling)
                    payload.update(return_token_ids=True,return_tokens_as_token_ids=True)
                r=ex.post('/v1/completions',payload,timeout=1800)
                assert r['usage']['completion_tokens']==tokens and all(c['finish_reason']=='length' for c in r['choices'])
                submissions['completed'].append(r['id']);return dict(r,seconds=time.monotonic()-start)
            except urllib.error.HTTPError as error:
                submissions['uncertain']+=1
                body=error.read().decode('utf-8',errors='replace')
                report['http_failure']=dict(status=error.code,body=body)
                save()
                if variant.startswith('row40_') and error.code==400 and 'Out of range float values are not JSON compliant' in body:
                    from kv_effect_evidence import NonfiniteResponse
                    raise NonfiniteResponse(error.code,body,time.monotonic()-start) from error
                raise RuntimeError('KV_HTTP_FAILURE:'+str(error.code)+':'+body) from error
            except BaseException:submissions['uncertain']+=1;raise
            finally:submissions['pending']-=1
        send(canary_prompt,4)
        configuration=rpc('configure',dict(variants=variants))
        for variant in variants:
            report=dict(status='STARTED',variant=variant,scopes=[],configure=configuration)
            report['selection']=rpc('select_variant',dict(variant=variant));report['site_negatives']=rpc('site_negatives');save()
            def drained(**unused):return dict(inflight=submissions['pending']+submissions['uncertain'],pending_submissions=submissions['pending'],aborts_completed=submissions['uncertain']==0)
            gate=PersistentIngress(validate_request=lambda r:None if r in ({'tokens':4},{'tokens':16}) else 'KV_REQUEST_RANGE_UNREVIEWED',drain_backend=drained)
            def canary():
                rpc('canary_start');send(canary_prompt,4);return rpc('canary_end')
            def create():return PersistentProductClient(ex,PersistentFaultConfig('external',variant),operator='v2-example',ingress=gate,run_canary=canary,canary_request={'tokens':4},control_boundary=lambda owner,snapshot:rpc('boundary',dict(owner=owner,snapshot=snapshot)),timeout=120)
            def traced(phase):
                from kv_effect_evidence import NonfiniteResponse,completed_fault_request
                trace('trace_start',phase=phase)
                try:
                    with gate.request({'tokens':16}):r=send(prompt,16)
                except NonfiniteResponse as error:
                    if phase!='fault':raise
                    observed=trace('trace_stop');report['nonfinite_observation']=observed;save()
                    proof=trace('completion_proof',owner=c.identity.owner)
                    report['nonfinite_completion_proof']=proof;save()
                    rid=completed_fault_request(proof,observed,c.identity.owner)
                    assert submissions['uncertain']==1
                    submissions['uncertain']=0;submissions['completed'].append(rid)
                    return dict(seconds=error.seconds,trace=observed,choices=None,effect_kind='NONFINITE_LOGITS',response_unavailable=dict(status=error.status,body=error.body),completion_proof=proof)
                r['trace']=trace('trace_stop');return r
            negative=create();negative.attach();report['missing_permit']=product_control_reply(negative.enable)
            assert report['missing_permit']['exit_code']==4;save()
            sha=hashlib.sha256(Path('/source/source_manifest.json').read_bytes()).hexdigest();report['source_manifest_sha256']=sha
            effect_raw=os.environ.get('DCAT_EFFECT_RAW')=='1'
            if effect_raw:
                if variant not in ROW14_VARIANTS+ROW40_VARIANTS:raise ValueError('KV_EFFECT_VARIANT_NOT_ADAPTED')
                rpc('permit',dict(attempt='effect-'+variant,source_sha=sha))
                from tools.effect_persistent_runner import collect
                report['effect_consistency']=collect(create=create,rpc=rpc,send=lambda text,sampling:send(text,4,sampling),
                    actual=configuration[0]['deployment'],source_sha=sha,root=root,variant=variant,trace=trace)
                report['effect_cleanup']=rpc('cleanup');save()
            for index in range(0 if effect_raw else 2):
                scope=dict(owner_index=index,warmup=[]);report['scopes'].append(scope);save()
                for unused in range(6):
                    r=traced('normal');scope['warmup'].append(r);save()
                    if len(scope['warmup'])>=2 and scope['warmup'][-1]['trace']==scope['warmup'][-2]['trace'] and all(v['finite'] for rank in r['trace'] for key in ('hidden','logits') for step in rank[key] for v in step):break
                else:raise RuntimeError('KV_BASELINE_UNSTABLE')
                scope['normal']=scope['warmup'][-1]
                rpc('permit',dict(attempt=variant+'-'+str(index),source_sha=sha));c=create();scope['owner']=c.identity.owner
                scope['attach']=c.attach();scope['members']=c.members;scope['enable']=c.enable();save()
                scope['fault']=traced('fault');scope['status']=c.status();scope['page_audit']=ex.collective_rpc('demoncat_kv_cancel_audit',args=());save()
                scope['disable']=c.disable();scope['detach']=c.detach();scope['cleanup']=rpc('cleanup');save()
                scope['off']=traced('off');scope['health']=traced('health');scope['recovery_exact']=scope['normal']['trace']==scope['off']['trace']==scope['health']['trace']
                def fixed(trace):return [{str(v['token_id']):v['logprob'] for v in step[0]['fixed_token_logprobs']} for step in trace['logits']]
                def positions(n,f):
                    if scope['fault'].get('effect_kind')!='NONFINITE_LOGITS':return compare_logprob_positions(fixed(n),fixed(f))
                    rows=[]
                    for index,(normal,actual) in enumerate(zip(n['logits'],f['logits'])):
                        if any(v['finite'] is False for v in actual):rows.append(dict(position=index+1,nonfinite_logits=True,probability_values_changed=None,probability_comparison='UNDEFINED_NONFINITE_LOGITS'))
                        else:
                            normal_lp={str(v['token_id']):v['logprob'] for v in normal[0]['fixed_token_logprobs']};actual_lp={str(v['token_id']):v['logprob'] for v in actual[0]['fixed_token_logprobs']}
                            row=compare_logprob_positions([normal_lp],[actual_lp])[0];row['position']=index+1;rows.append(row)
                    return rows
                scope['fixed_token_changes_by_rank']=[dict(rank=n['rank'],positions=positions(n,f)) for n,f in zip(scope['normal']['trace'],scope['fault']['trace'])]
                scope['probability_effect']=any(p['probability_values_changed'] for r in scope['fixed_token_changes_by_rank'] for p in r['positions'])
                scope['nonfinite_effect']=scope['fault'].get('effect_kind')=='NONFINITE_LOGITS'
                save();assert scope['recovery_exact'] and (scope['probability_effect'] or scope['nonfinite_effect']),'KV_EFFECT_OR_RECOVERY_NOT_PROVEN'
                assert all(r['leases']==r['owners']==0 for r in scope['cleanup'])
            report['status']='THREE_CYCLE_KV_COMPLETE_PENDING_REVIEW' if effect_raw else 'TWO_OWNER_KV_COMPLETE_PENDING_REVIEW';save()
        report['observer_cleanup']=rpc('finish');save()
        if len(variants)>1:
            aggregate['status']='ALL_VARIANTS_COMPLETE_PENDING_REVIEW';save()
    except BaseException:report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if server is not None:
            server.terminate()
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:server.kill();server.wait()

if __name__=='__main__':
    root=Path('/evidence/owned-plugin');meta=root/'dcat_page_probe-0.0.0.dist-info';meta.mkdir(parents=True)
    (meta/'METADATA').write_text('Metadata-Version: 2.1\nName: dcat-page-probe\nVersion: 0.0.0\n')
    (meta/'entry_points.txt').write_text('[vllm.general_plugins]\ndcat_page_probe = demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_engine:register\n')
    os.environ['PYTHONPATH']=str(root)+os.pathsep+os.environ.get('PYTHONPATH','')
    os.environ['DCAT_V2_KV_PAGE_PROBE']='1';os.environ['DCAT_V2_KV_PRODUCT']='1'
    main()
