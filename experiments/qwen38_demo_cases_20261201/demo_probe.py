"""Experimental HTTP driver; imported product code is never modified."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import urllib.request
from product_http_probe import AcceptanceExtension as BaseExtension, HTTPExecutor

PROMPTS = ['Name a city with a river.', 'Explain how a bicycle moves.',
           'What is seven plus six?',
           'How many even integers are in [3, 8, 14, 7, 20, 11, 42]? Reply with only the integer.']
MECHANISMS = {'under4': '18.variance_under4', 'alias': '15.alias_detach', '39op': '39.output_proxy'}


def fingerprint(t, raw_sink=None):
    import torch
    from torch.utils._python_dispatch import _disable_current_modes
    with _disable_current_modes():
        t=t.detach()
        raw=t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        result=dict(shape=list(t.shape), dtype=str(t.dtype), sha256=hashlib.sha256(raw).hexdigest(),
                    elements=t.numel(), nan=int(torch.isnan(t).sum().item()),
                    positive_inf=int(torch.isposinf(t).sum().item()),
                    negative_inf=int(torch.isneginf(t).sum().item()))
        if raw_sink is not None:raw_sink(raw,result)
        return result


class Trace:
    def __init__(self, worker, case=None, stage=None, max_tokens=4):
        self.tensor_files=[]
        self.worker=worker; self.runner=worker.model_runner; self.rows=[]; self.hooks=[]
        self.writes=[];self.first_nan=None;self.first_inf=None;self.write_patch=None
        self.obj=self.runner; self.present='execute_model' in vars(self.obj)
        self.saved=vars(self.obj).get('execute_model'); original=self.obj.execute_model
        def execute(*args,**kwargs):
            result=original(*args,**kwargs)
            observer=getattr(self.worker,'_demo_statistics',None)
            if observer is not None and hasattr(observer,'after_execute'):observer.after_execute()
            state=getattr(self.runner,'execute_model_state',None)
            if state is not None and state.logits is not None:
                index=len(self.rows);request=index//max_tokens;offset=index%max_tokens
                persist=stage in ('baseline','baseline_repeat','capture_baseline','fault','fault_repeat','capture_fault','off','health') and offset<2
                row={}
                for name,tensor in [('hidden',state.sample_hidden_states),('full_hidden',state.hidden_states),('logits',state.logits)]:
                    def sink(raw,fp,_name=name):
                        from tensor_evidence import save_raw
                        self.tensor_files.append(save_raw('/evidence',worker.rank,stage,request,'prefill' if offset==0 else 'decode1',_name,raw,fp))
                    row[name]=fingerprint(tensor,sink if persist else None)
                self.rows.append(row)
            return result
        self.wrapper=execute; self.obj.execute_model=execute
        if case=='39op':
            import torch
            from torch.utils._python_dispatch import _disable_current_modes
            from fault_injection.engines.region_lease import RegionLeases
            previous=RegionLeases.write
            def write(leases,token,value):
                with _disable_current_modes():
                    t=leases.active[token]['tensor']
                    before=t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                result=previous(leases,token,value)
                with _disable_current_modes():
                    after=t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                    self.writes.append(dict(owner=leases.owner,lease=token,step=len(self.rows),dtype=str(t.dtype),
                        before_hex=before.hex(),after_hex=after.hex(),all_positive_inf=bool(torch.isposinf(t).all().item())))
                return result
            RegionLeases.write=write;self.write_patch=(RegionLeases,previous,write)
            def visit(value):
                if isinstance(value,torch.Tensor):yield value
                elif isinstance(value,(tuple,list)):
                    for v in value:yield from visit(v)
            for name,module in self.runner.model.named_modules():
                if '.layers.' not in name:continue
                if not any(s in type(module).__name__ for s in ('Linear','Norm','DecoderLayer')):continue
                def observe(mod,args,out,_name=name):
                    if self.first_nan is not None:return
                    with _disable_current_modes():
                        for i,t in enumerate(visit(out)):
                            if not t.is_floating_point():continue
                            nan=int(torch.isnan(t).sum().item());inf=int(torch.isinf(t).sum().item())
                            if inf and self.first_inf is None:self.first_inf=dict(module=_name,output=i,step=len(self.rows),nan=nan,inf=inf)
                            if nan:self.first_nan=dict(module=_name,output=i,step=len(self.rows),nan=nan,inf=inf);break
                self.hooks.append(module.register_forward_hook(observe))

    def stop(self):
        assert vars(self.obj).get('execute_model') is self.wrapper,'TRACE_OWNER_CHANGED'
        if self.present:self.obj.execute_model=self.saved
        else:del self.obj.execute_model
        for hook in self.hooks:hook.remove()
        if self.write_patch:
            cls,previous,wrapped=self.write_patch
            assert cls.write is wrapped,'TRACE_LEASE_WRAPPER_CHANGED'
            cls.write=previous
        return dict(rank=self.worker.rank,steps=self.rows,tensor_files=self.tensor_files,restored=True,writes=self.writes,
                    first_observed_nan=self.first_nan,first_observed_inf=self.first_inf,
                    location_scope='linear/norm/decoder module return boundaries; not every kernel interior')


class Statistics:
    """API statistics only, wired after stable warmup, bounded three windows/round."""
    def __init__(self,worker,case):
        sys.path.append('/observerdeps')
        import torch
        from observer_compat import PacketMetadata,isolate_statistics_hooks
        self.packet_metadata=PacketMetadata(torch)
        self.metadata_repairs=[]
        from msprobe.pytorch import PrecisionDebugger
        from msprobe.pytorch.dump.api_dump.hook_module import HOOKModule
        isolate_statistics_hooks(HOOKModule)
        config=dict(task='statistics',level='L1',rank=[],step=[],async_dump=False,
            dump_path='/evidence/msprobe_rank'+str(worker.rank),
            statistics=dict(scope=[],list=[],data_mode=['all'],summary_mode='statistics'))
        path=Path('/evidence')/('msprobe_config_rank'+str(worker.rank)+'.json');path.write_text(json.dumps(config))
        self.debugger=PrecisionDebugger(config_path=str(path));self.hooks=[];self.active=None;self.enabled=False;self.seen=set();self.windows=[];self.stage=None
        modules=dict(worker.model_runner.model.named_modules())
        target=3 if case=='alias' else 0
        layers=[n for n in modules if n.endswith('.layers.'+str(target))]
        assert len(layers)==1,'STATISTICS_LAYER_ZERO_NOT_UNIQUE'
        zero=layers[0];one=zero.rsplit('.',1)[0]+'.'+str(target+1);norm=zero.rsplit('.layers.',1)[0]+'.norm'
        self.targets=[zero,one,norm,'compute_logits']
        self.hooks.append(modules[zero].register_forward_pre_hook(lambda *unused:self.begin('layer0_1')))
        self.hooks.append(modules[one].register_forward_hook(lambda *unused:self.end('layer0_1')))
        self.hooks.append(modules[norm].register_forward_pre_hook(lambda *unused:self.begin('final_norm')))
        self.hooks.append(modules[norm].register_forward_hook(lambda *unused:self.end('final_norm')))
        logits=[m for n,m in modules.items() if n.endswith('.logits_processor') or n=='logits_processor']
        assert len(logits)==1,'STATISTICS_LOGITS_PROCESSOR_NOT_UNIQUE'
        self.hooks.append(logits[0].register_forward_pre_hook(lambda *unused:self.begin('logits')))
        self.hooks.append(logits[0].register_forward_hook(lambda *unused:self.end('logits')))

    def begin(self,name):
        if not self.enabled or name in self.seen:return
        assert self.active is None,'STATISTICS_WINDOW_OVERLAP'
        self.debugger.start()
        self.metadata_repairs.extend(self.packet_metadata.restore_metadata())
        self.active=name

    def end(self,name):
        if self.active!=name:return
        self.debugger.stop();self.debugger.step();self.active=None;self.seen.add(name)
        self.windows.append(dict(stage=self.stage,window=name))

    def arm(self,stage):
        assert self.active is None
        self.stage=stage;self.enabled=True;self.seen=set()

    def disarm(self):
        assert self.active is None;self.enabled=False
        return dict(windows=self.windows,targets=self.targets,observer_packet_metadata=sorted(set(self.metadata_repairs)))


class DemoExtension(BaseExtension):
    def demoncat_demo(self, action, options):
        if action=='identity':
            from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
            return dict(rank=self.rank,identity=observe_deployment(self,self.model_runner.model))
        if action=='fia_capture_install':
            from fault33_operator import Capture
            self._fia_capture=Capture(self);return dict(rank=self.rank,site=self._fia_capture.site)
        if action=='fia_capture_remove':
            result=self._fia_capture.stop();del self._fia_capture;return result
        if action=='fia_replay':
            from fault33_operator import replay
            return replay(self.rank)
        if action=='statistics_install':
            assert not hasattr(self,'_demo_statistics')
            if os.environ.get('DEMO_MIX')=='1':
                from mix_statistics import MixStatistics
                self._demo_statistics=MixStatistics(self,options['case'])
            else:self._demo_statistics=Statistics(self,options['case'])
            return dict(rank=self.rank,targets=self._demo_statistics.targets)
        if action=='statistics_arm':
            self._demo_statistics.arm(options['stage']);return dict(rank=self.rank,armed=True)
        if action=='statistics_disarm':return dict(rank=self.rank,**self._demo_statistics.disarm())
        if action=='research_install':
            import torch
            from fault_injection.engines.region_lease import RegionLeases
            from fault_injection.sites.norm18_variance import Variance18Under4Site
            from fault_injection.sites.alias15 import Alias15Site
            from fault_injection.sites.projection39 import Projection39Site
            assert not hasattr(self,'_demo_site')
            def complete(stream):
                event=torch.npu.Event();event.record(stream);event.synchronize()
            leases=RegionLeases(options['owner'],1,stream=torch.npu.current_stream,complete=complete)
            cls={'under4':Variance18Under4Site,'alias':Alias15Site,'39op':Projection39Site}[options['case']]
            self._demo_site=cls(self.model_runner.model,self.model_runner,fault=True,region_leases=leases)
            self._demo_site.install()
            return dict(rank=self.rank,entry='RESEARCH_DIRECT_EXISTING_SITE_NOT_PRODUCT',sites=self._demo_site.sites)
        if action=='research_remove':
            from fault_injection.product_contract import COUNTERS
            import gzip
            obj=self._demo_site
            events=obj.events
            counts=dict.fromkeys(COUNTERS,0)
            for event in events:
                counts['observed']+=1
                counts['eligible']+=int(event.get('eligible',True))
                counts['attempted']+=int(event.get('eligible',True))
                for key in ('applied','consumed','restored','failed'):counts[key]+=int(bool(event.get(key)))
                counts['changed']+=int(event.get('changed',0)>0)
            path=Path('/evidence')/('research-'+options['owner']+'-rank'+str(self.rank)+'.json.gz')
            with gzip.open(path,'wt',encoding='utf-8') as out:json.dump(events,out)
            obj.close()
            result=dict(rank=self.rank,counts=counts,resources_zero=obj.pending==0,event_file=path.name,event_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            del self._demo_site
            return result
        if action=='trace_start':
            assert not hasattr(self,'_demo_trace')
            self._demo_trace=Trace(self,options.get('case'),options.get('stage'),options.get('max_tokens',4));return dict(rank=self.rank,started=True)
        if action=='trace_stop':
            out=self._demo_trace.stop();del self._demo_trace;return out
        raise ValueError(action)


class DirectExecutor:
    """Actual InprocClient with unchanged ProductClient automatic request discovery."""
    def __init__(self,llm):self.llm=llm
    def collective_rpc(self,method,*,args=(),kwargs=None,timeout=120):
        return self.llm.collective_rpc(method,args=args,kwargs=kwargs or {},timeout=timeout)
    def post(self,path,payload):
        from vllm import SamplingParams
        assert path=='/v1/completions'
        params=SamplingParams(temperature=payload['temperature'],seed=payload['seed'],
                              max_tokens=payload['max_tokens'],logprobs=payload['logprobs'])
        output=self.llm.generate([payload['prompt']],params,use_tqdm=False)[0]
        result=output.outputs[0]
        return dict(id=output.request_id,choices=[dict(text=result.text,finish_reason=result.finish_reason,
            token_ids=list(result.token_ids),logprobs=dict(tokens=['token_id:'+str(i) for i in result.token_ids],
                top_logprobs=[{str(k):v.logprob for k,v in step.items()} for step in result.logprobs],
                top5=[{str(k):dict(logprob=v.logprob,rank=v.rank,text=v.decoded_token if v.decoded_token is not None else self.llm.get_tokenizer().decode([k])) for k,v in step.items() if v.rank<=5} for step in result.logprobs]))])


def signature(row):
    return [r['steps'] for r in row['ranks']]


def finite(row):
    return all(t['nan']==t['positive_inf']==t['negative_inf']==0
               for r in row['ranks'] for step in r['steps'] for t in step.values())


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',choices=MECHANISMS,required=True)
    p.add_argument('--research32',action='store_true')
    p.add_argument('--capture',action='store_true')
    p.add_argument('--http-reference',action='store_true')
    p.add_argument('--fault33',action='store_true')
    a=p.parse_args();root=Path('/evidence');mechanism=MECHANISMS[a.case]
    report=dict(status='STARTED',case=a.case,mechanism=mechanism,mode='PRODUCT_4_TOKEN',
                capture_phases=['baseline','fault'] if os.environ.get('DEMO_MIX')=='1' else None,
                capture_scope='prefill_decode1' if os.environ.get('DEMO_MIX')=='1' else 'legacy',
                prompts=PROMPTS,runs=[],scopes=[],max_tokens=32 if a.research32 else 4)
    if a.research32:report['mode']='RESEARCH_DIRECT_EXISTING_SITE_NOT_PRODUCT'
    def save(): (root/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    save();server=None;llm=None
    try:
        cmd=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model',
             '--served-model-name','demo','--host','127.0.0.1','--port','18937',
             '--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2',
             '--distributed-executor-backend','mp','--enforce-eager','--no-enable-prefix-caching',
             '--no-async-scheduling','--enable-chunked-prefill','--max-num-batched-tokens','1024',
             '--max-model-len','1024','--max-num-seqs','1','--gpu-memory-utilization','0.8',
             '--seed','42','--trust-remote-code','--worker-extension-cls','demo_probe.DemoExtension',
             '--limit-mm-per-prompt','{"image":0,"video":0}']
        if a.http_reference:
            report['server_command']=cmd;save()
            server=subprocess.Popen(cmd,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
            ex=HTTPExecutor('http://127.0.0.1:18937')
            for _ in range(360):
                if server.poll() is not None:raise RuntimeError('SERVER_START_FAILED')
                try:
                    with urllib.request.urlopen(ex.base+'/health',timeout=2):break
                except Exception:time.sleep(1)
            else:raise RuntimeError('SERVER_START_TIMEOUT')
        else:
            from vllm import LLM
            llm=LLM(model='/model',dtype='bfloat16',quantization='ascend',tensor_parallel_size=2,
                distributed_executor_backend='mp',enforce_eager=True,enable_prefix_caching=False,
                async_scheduling=False,enable_chunked_prefill=True,max_num_batched_tokens=1024,
                max_model_len=1024,max_num_seqs=1,gpu_memory_utilization=.8,seed=42,
                speculative_config=None,kv_transfer_config=None,trust_remote_code=True,
                worker_extension_cls='demo_probe.DemoExtension',limit_mm_per_prompt={'image':0,'video':0})
            client=llm.llm_engine.engine_core
            report['engine_client_type']=type(client).__module__+'.'+type(client).__qualname__
            assert type(client).__name__=='InprocClient','INPROC_CLIENT_REQUIRED'
            ex=DirectExecutor(llm);save()
        report['runtime_identity']=ex.collective_rpc('demoncat_demo',args=('identity',{}));save()
        def send(prompt,max_tokens=None):
            return ex.post('/v1/completions',dict(model='demo',prompt=prompt,temperature=0,seed=42,
                max_tokens=max_tokens or report['max_tokens'],logprobs=5,return_tokens_as_token_ids=True))
        def run(stage):
            ex.collective_rpc('demoncat_demo',args=('trace_start',dict(case=a.case,stage=stage,max_tokens=report['max_tokens'])))
            started=time.monotonic()
            try:outputs=[send(t) for t in PROMPTS]
            finally:ranks=ex.collective_rpc('demoncat_demo',args=('trace_stop',{}))
            row=dict(stage=stage,seconds=time.monotonic()-started,outputs=outputs,ranks=ranks)
            report['runs'].append(row);save()
            print(json.dumps(dict(stage=stage,seconds=row['seconds'],texts=[o['choices'][0]['text'] for o in outputs]),ensure_ascii=False),flush=True)
            return row
        previous=None
        for n in range(6):
            current=run('warmup'+str(n))
            if finite(current) and previous is not None and signature(current)==signature(previous):break
            previous=current
        else:raise RuntimeError('BASELINE_UNSTABLE')
        report['warmup_passed']=True
        baseline=run('baseline');repeat=run('baseline_repeat')
        assert finite(baseline) and signature(baseline)==signature(repeat),'BASELINE_REPEAT_DIFFER'
        if a.fault33:
            report['mode']='FAULT33_READONLY_CAPTURE_AND_OPERATOR_REPLAY'
            report['capture_install']=ex.collective_rpc('demoncat_demo',args=('fia_capture_install',{}))
            captured_input=run('fia_input_capture')
            report['capture_remove']=ex.collective_rpc('demoncat_demo',args=('fia_capture_remove',{}))
            assert signature(captured_input)==signature(baseline),'FIA_CAPTURE_NOT_TRANSPARENT'
            assert all(set(r['captures'])=={'prefill','decode'} for r in report['capture_remove']),'FIA_TWO_PHASES_NOT_CAPTURED'
            report['replay']=ex.collective_rpc('demoncat_demo',args=('fia_replay',{}),timeout=600)
            report['status']='COMPLETED_PENDING_REVIEW';save();return 0
        if a.capture:
            reference=json.loads(Path('/source/qualified.json').read_text())
            assert reference['case']==a.case and reference['mode']==report['mode']
            assert reference['recovery_exact'] and reference['fault_answer_repeat_exact']
            report['reference_sha256']=hashlib.sha256(Path('/source/qualified.json').read_bytes()).hexdigest()
            report['statistics_install']=ex.collective_rpc('demoncat_demo',args=('statistics_install',dict(case=a.case)))
            def captured(stage):
                ex.collective_rpc('demoncat_demo',args=('statistics_arm',dict(stage=stage)))
                try:return run('capture_'+stage)
                finally:report.setdefault('statistics_windows',[]).append(ex.collective_rpc('demoncat_demo',args=('statistics_disarm',{})));save()
            capbaseline=captured('baseline')
            assert signature(capbaseline)==signature(baseline),'OBSERVER_BASELINE_NOT_TRANSPARENT'
        if a.research32:
            for index,stage in enumerate(('fault','fault_repeat')):
                owner='research-owner-'+str(index)
                scope=dict(owner=owner,install=ex.collective_rpc('demoncat_demo',args=('research_install',dict(owner=owner,case=a.case))))
                report['scopes'].append(scope);save()
                row=run(stage)
                if a.capture and index==0:
                    capfault=captured('fault')
                    assert signature(capfault)==signature(row),'OBSERVER_FAULT_NOT_TRANSPARENT'
                scope['cleanup']=ex.collective_rpc('demoncat_demo',args=('research_remove',dict(owner=owner)));save()
            off=run('off');health=run('health')
            report['recovery_exact']=signature(off)==signature(health)==signature(baseline)
            f,g=[next(r for r in report['runs'] if r['stage']==s) for s in ('fault','fault_repeat')]
            def answers(row):return [(o['choices'][0]['text'],o['choices'][0]['logprobs']['tokens']) for o in row['outputs']]
            report['fault_answer_repeat_exact']=answers(f)==answers(g)
            report['fault_full_repeat_exact']=signature(f)==signature(g)
            if a.capture and os.environ.get('DEMO_MIX')!='1':
                capoff=captured('off')
                report['observer_transparent']=signature(capoff)==signature(off)
                assert report['observer_transparent'],'OBSERVER_OFF_NOT_TRANSPARENT'
            report['status']='COMPLETED_PENDING_REVIEW';save()
            return 0
        canary='Explain briefly why the sky appears blue.'
        ex.collective_rpc('demoncat_acceptance_bootstrap',args=('capture_start',{}));send(canary)
        cap=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('capture_stop',{}))
        assert len(cap)==2 and cap[0][0]['tokens']==cap[1][0]['tokens']
        manifest='/source/source_manifest.json';msha=hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
        number,variant=mechanism.split('.',1)
        config=dict(schema='demoncat.product.deployment.v1',profile=mechanism,
            fault=dict(fault_id=int(number),variant=variant,implementation_version='1'),model='/model',tp=2,
            mode='PRODUCT_ACCEPTANCE_ONLY',source='BLUE_COMBINATION',source_manifest=manifest,
            source_manifest_sha256=msha,native_library=None,native_sha256=None,
            canary=dict(prompt=canary,image=None,max_tokens=4),evidence_directory='/evidence')
        path=root/'deployment.json';path.write_text(json.dumps(config))
        report['configure']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('configure',dict(paths=[str(path)],canary_tokens={mechanism:cap[0][0]['tokens']})))
        from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
        for index,stage in enumerate(('fault','fault_repeat')):
            scope=dict(owner_index=index);report['scopes'].append(scope)
            scope['permit']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('permit',dict(mechanisms=[mechanism],attempt='demo-'+str(index),source_manifest_sha256=msha)))
            client=ProductClient.from_deployment(ex,str(path),operator='product-acceptance',run_canary=lambda spec:send(spec['prompt']),drain=lambda:None,timeout=180)
            scope['attach']=client.attach();scope['capabilities']=client.capabilities();save()
            scope['enable']=client.enable();save()
            row=run(stage)
            if a.capture and os.environ.get('DEMO_MIX')=='1':
                expected=next(x for x in reference['runs'] if x['stage']==stage)
                exact=lambda r:[(o['choices'][0]['text'],o['choices'][0]['token_ids']) for o in r['outputs']]
                assert exact(row)==exact(expected),'ACCEPTED_ANSWER_MISMATCH'
            if a.capture and index==0:
                capfault=captured('fault')
                assert signature(capfault)==signature(row),'OBSERVER_FAULT_NOT_TRANSPARENT'
            scope['status']=client.status();save()
            scope['disable']=client.disable();scope['detach']=client.detach()
            scope['cleanup']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('remove_permit',{}));save()
        off=run('off');health=run('health')
        report['recovery_exact']=signature(off)==signature(health)==signature(baseline)
        f,g=[next(r for r in report['runs'] if r['stage']==s) for s in ('fault','fault_repeat')]
        def answer_sig(row):return [(o['choices'][0]['text'],o['choices'][0]['logprobs']['tokens']) for o in row['outputs']]
        report['fault_answer_repeat_exact']=answer_sig(f)==answer_sig(g)
        report['fault_full_repeat_exact']=signature(f)==signature(g)
        if a.capture and os.environ.get('DEMO_MIX')!='1':
            capoff=captured('off')
            report['observer_transparent']=signature(capoff)==signature(off)
            assert report['observer_transparent'],'OBSERVER_OFF_NOT_TRANSPARENT'
        report['audit']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('audit',{}))
        report['status']='COMPLETED_PENDING_REVIEW';save()
    except BaseException as error:
        report.update(status='FAILED',error=repr(error),traceback=traceback.format_exc());save()
    finally:
        if server is not None:
            server.terminate()
            try:server.wait(timeout=40)
            except subprocess.TimeoutExpired:server.kill();server.wait(timeout=20)
        if llm is not None and report['status']=='COMPLETED_PENDING_REVIEW':
            shutdown=getattr(llm.llm_engine.engine_core,'shutdown',None)
            if callable(shutdown):shutdown()
    print(json.dumps(dict(status=report['status'],error=report.get('error'))),flush=True)
    if report['status']=='FAILED':os._exit(2)  # Fatal isolated worker: container exit, never claim recovery.
    return 0 if report['status']=='COMPLETED_PENDING_REVIEW' else 2


if __name__=='__main__':raise SystemExit(main())
