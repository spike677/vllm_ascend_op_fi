"""Real HTTP product acceptance for row38; never a production bootstrap."""
import hashlib,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from product_http_probe import AcceptanceExtension,HTTPExecutor

MECHANISM='external.row38_entry_int8'

def observation_ids(top_ids, extra_ids, vocab_size):
    if (type(extra_ids) is not list or any(type(i) is not int or not 0<=i<vocab_size for i in extra_ids)):
        raise ValueError('TRACE_EXTRA_VOCAB_IDS_INVALID')
    return list(dict.fromkeys(list(top_ids)+extra_ids))


class RowsExtension(AcceptanceExtension):
    def rows_control(self,action,options):
        import torch
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import configure_deployment_acceptance,authority_for
        if action=='no_fault_audit':
            if options:raise ValueError('NO_FAULT_AUDIT_NO_OPTIONS')
            return dict(rank=self.rank,pid=os.getpid(),runtime_exists=hasattr(self,'_demoncat_worker_fault_runtime'),
                bindings=len(getattr(self,'_demoncat_continuous_bindings',{})),observer_active=hasattr(self,'_row_trace_hooks'))
        if action=='configure':
            from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalSite,register_external_site,factory_sha256
            from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
            from demoncat.runtime.vllm_ascend.worker_extension.product_binding import configure_product_profiles
            from fault_injection.sites.collective38 import Collective38Site
            authority=authority_for(self) or configure_deployment_acceptance(self,source='BLUE_COMBINATION',authorize_operator=lambda p,a:p=='product-acceptance')
            spec=ExternalSite(MECHANISM,Collective38Site,factory_sha256(Collective38Site),observe_deployment(self,self.model_runner.model),max_generation_tokens=16)
            result=register_external_site(self,spec,authority=authority,operator='product-acceptance')
            configure_product_profiles(self,profiles={MECHANISM:dict(mechanism=MECHANISM,mode='PRODUCT_ACCEPTANCE_ONLY',canary_prompts=[options['canary_tokens']])},authority=authority,operator='product-acceptance')
            return dict(result,pid=os.getpid(),rank=self.rank)
        if action=='trace_start':
            from fault_injection.sites.mla28 import fingerprint
            assert not hasattr(self,'_row_trace_hooks')
            self._row_trace={'hidden':[],'logits':[]}
            self._row_trace_phase=options['phase']
            request_rows=None
            if options.get('request_rows'):
                from recovery_request_rows import RequestRows
                request_rows=RequestRows(self.model_runner)
                self._row_request_rows=request_rows
            if self._row_trace_phase=='normal' and options.get('hash_only') is not True:self._row_reference_ids=[]
            def observe(kind):
                def hook(mod,args,output):
                    values=[output] if torch.is_tensor(output) else list(output) if isinstance(output,(list,tuple)) else []
                    if request_rows is not None:request_rows.observe(kind,values)
                    records=[]
                    for x in values:
                        if not torch.is_tensor(x):continue
                        record=dict(shape=list(x.shape),dtype=str(x.dtype),sha256=fingerprint(x),finite=bool(torch.isfinite(x).all().item()))
                        if options.get('nonfinite_evidence'):
                            from tools.nonfinite_effect import counts
                            record['nonfinite']=counts(x)
                        if kind=='logits' and options.get('hash_only') is not True and record['finite']:
                            assert x.ndim==2 and x.shape[0]==1,'ROW38_LOGITS_REQUEST_ROW_UNPROVEN'
                            logits=x.detach().float().cpu()[0]
                            if self._row_trace_phase=='normal':
                                ids=observation_ids(torch.topk(logits,20).indices.tolist(),options.get('extra_token_ids',[]),logits.numel());self._row_reference_ids.append(ids)
                            else:ids=self._row_reference_ids[len(self._row_trace[kind])]
                            lp=torch.log_softmax(logits,dim=-1)
                            record['fixed_token_logprobs']=[dict(token_id=i,logprob=float(lp[i]),probability=float(lp[i].exp())) for i in ids]
                            record['probability_source']='FULL_OBSERVED_LOGITS_CPU_FP32_LOG_SOFTMAX_BASELINE_TOP20_IDS'
                            if options.get('extra_token_ids'):record['probability_source']+='_AND_DECLARED_TARGET_IDS'
                        records.append(record)
                    self._row_trace[kind].append(records)
                return hook
            model=self.model_runner.model
            from vllm.model_executor.layers.logits_processor import LogitsProcessor
            processors=[(n,m) for n,m in model.named_modules() if isinstance(m,LogitsProcessor)]
            assert len(processors)==1,repr([(n,type(m).__name__) for n,m in processors])
            self._row_trace_hooks=[model.register_forward_hook(observe('hidden')),processors[0][1].register_forward_hook(observe('logits'))]
            if options.get('layer_rows'):
                from batch_layer_rows import LayerRows
                self._row_layer_rows=LayerRows(self.model_runner)
            if options.get('nonfinite_evidence'):
                from tools.nonfinite_effect import BoundaryObserver
                self._row_boundary_observer=BoundaryObserver(model)
            return dict(rank=self.rank,pid=os.getpid(),logits_site=processors[0][0])
        if action=='trace_stop':
            if hasattr(self,'_row_layer_rows'):
                try:self._row_trace['layer_rows']=self._row_layer_rows.close()
                finally:del self._row_layer_rows
            if hasattr(self,'_row_boundary_observer'):
                self._row_boundary_observer.close()
                self._row_trace['first_nonfinite_boundary']=self._row_boundary_observer.events
                del self._row_boundary_observer
            for h in self._row_trace_hooks:h.remove()
            del self._row_trace_hooks
            if hasattr(self,'_row_request_rows'):
                try:self._row_trace['request_rows']=self._row_request_rows.finish()
                finally:del self._row_request_rows
            result=dict(self._row_trace,rank=self.rank,pid=os.getpid());del self._row_trace
            return result
        if action=='site_negatives':
            from fault_injection.sites.collective38 import Collective38Site
            results={}
            for name,kw in [('wrong_layer',dict(target_layer='absent')),('unknown_mode',dict(mode='not-reviewed'))]:
                try:Collective38Site(self.model_runner.model,self.model_runner,fault=True,region_leases=None,**kw)
                except RuntimeError as e:results[name]=str(e)
                else:raise AssertionError(name)
            return dict(results,rank=self.rank,pid=os.getpid())
        raise ValueError('ROWS_ACTION_UNKNOWN')


def main():
    from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalFaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
    from fault_injection.engines.collective_quant_error import compare_logprob_positions
    root=Path('/evidence');report=dict(status='STARTED',mechanism=MECHANISM,scopes=[]);server=None
    def save(): (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        cmd=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance','--host','127.0.0.1','--port','18937','--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp','--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill','--max-num-batched-tokens','1024','--max-model-len','1024','--max-num-seqs','1','--block-size','128','--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code','--worker-extension-cls','row38_product.RowsExtension','--limit-mm-per-prompt','{"image":0,"video":0}']
        server=subprocess.Popen(cmd,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for unused in range(360):
            if server.poll() is not None:raise RuntimeError('ROW38_SERVER_START_FAILED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise RuntimeError('ROW38_SERVER_TIMEOUT')
        def rpc(action,**options):return ex.collective_rpc('rows_control',args=(action,options))
        def boot(action,**options):return ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,options))
        prompt='Read these numbers: '+', '.join(str(x) for x in range(1,90))+'. Explain why adding two even numbers gives an even number.'
        canary='Explain briefly why the sky appears blue.'
        def inference(text,max_tokens=16):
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
        def client():return ProductClient(ex,ExternalFaultConfig('external','row38_entry_int8'),profile=MECHANISM,operator='product-acceptance',run_canary=lambda:inference(canary,4),drain=lambda:None,timeout=120)
        denied=client();denied.attach();report['missing_permit']=product_control_reply(denied.enable)
        assert report['missing_permit']['exit_code']==4,report['missing_permit']
        report['after_negative']=boot('audit');save()
        for index in range(2):
            scope={'owner_index':index};report['scopes'].append(scope);save()
            scope['warmup']=[]
            for unused in range(6):
                result=traced('normal');scope['warmup'].append(result)
                if len(scope['warmup'])>=2 and scope['warmup'][-1]['trace']==scope['warmup'][-2]['trace'] and all(v['finite'] for r in result['trace'] for key in ('hidden','logits') for step in r[key] for v in step):break
            else:raise RuntimeError('ROW38_BASELINE_UNSTABLE')
            scope['normal']=scope['warmup'][-1]
            boot('permit',mechanisms=[MECHANISM],attempt='row38-'+str(index),source_manifest_sha256=source_sha)
            c=client();scope['attach']=c.attach();scope['members']=c.members;scope['owner']=c.clients[0].owner;scope['capabilities']=c.capabilities();scope['enable']=c.enable();save()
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
            scope['all_positions_changed']=all(len(r['positions'])==16 and all(p['probability_values_changed'] for p in r['positions']) for r in scope['fixed_token_changes_by_rank'])
            scope['audit']=boot('audit')
            assert scope['recovery_exact'],'ROW38_FULL_RECOVERY_NOT_EXACT'
            assert scope['all_positions_changed'],'ROW38_POSITION_PROBABILITY_NOT_CHANGED'
            assert all(r['leases']==r['owners']==r['bindings']==r['wrappers']==0 for r in scope['audit']),scope['audit']
            save()
        if os.environ.get('DCAT_EFFECT_RAW')=='1':
            boot('permit',mechanisms=[MECHANISM],attempt='effect-comm38',source_manifest_sha256=source_sha)
            from tools.effect_communication_runner import collect
            actual=report['scopes'][-1]['disable']['cleanup']['unregister'][0]['response']['provider_state']['deployment_acceptance_use']['actual']
            report['effect_consistency']=collect(ex=ex,client_factory=client,boot=lambda action,**kw:boot(action,**kw),
                actual=actual,mechanism=MECHANISM,source_sha=source_sha,root=root)
            report['effect_cleanup']=boot('remove_permit');save()
        report['status']='TWO_OWNERS_COMPLETE_MISSING_RANK_NEGATIVE_PENDING';save()
    except BaseException:report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if server is not None:
            server.terminate()
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:server.kill();server.wait()

if __name__=='__main__':main()
