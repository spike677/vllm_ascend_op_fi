"""Installed B.3 row7, paired full-model msprobe statistics/mix; tool only."""
import asyncio,hashlib,json,os,time,traceback
from pathlib import Path
ROOT=Path('/evidence')
NAME='b3.row7.mlp_contribution_loss'
def rpc(wrapper,action,options=None):
    from vllm.v1.worker.worker_base import WorkerWrapperBase
    w=wrapper.worker if isinstance(wrapper,WorkerWrapperBase) else wrapper
    r=w.model_runner;options=options or {}
    if action=='observer_init':
        from alias_mix_statistics import AliasMixStatistics
        w._capture=AliasMixStatistics(w,8)
        return dict(rank=w.rank,ready=True)
    if action=='begin':
        o=w._capture;o.windows=[];o.schedules=[]
        if options['capture']:o.arm(options['stage'])
        original=r.execute_model
        def execute(*a,**kw):
            try:return original(*a,**kw)
            finally:o.after_execute()
        w._capture_execute=(original,execute);r.execute_model=execute
        if hasattr(w,'_b3_candidate'):w._b3_candidate.logits.clear()
        return dict(rank=w.rank,stage=options['stage'])
    if action=='end':
        original,execute=w._capture_execute
        assert r.execute_model is execute,'OBSERVER_EXECUTE_OWNER_CHANGED'
        r.execute_model=original;del w._capture_execute
        result=dict(rank=w.rank)
        if options['capture']:result['capture']=w._capture.disarm()
        if hasattr(w,'_b3_candidate'):
            import torch
            rt=w._b3_candidate;result['status']=rt.status()
            signatures=[]
            for rid,steps in rt.logits.items():
                seq=[]
                for step in steps:
                    full=step['full'];assert full is not None,'FULL_LOGITS_REQUIRED'
                    raw=full.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
                    seq.append(hashlib.sha256(raw).hexdigest())
                signatures.append(seq)
            result['logits_sha256']=signatures
        return result
    raise ValueError(action)

async def main():
    from vllm import LLM,SamplingParams
    from dcatpfi_tools.b3_control import Control
    report=dict(status='STARTED',public_name='mlp.contribution_loss',internal_name=NAME,
        scope='full model statistics/mix, prefill + 7 decode, TP2',runs=[],
        control_path='installed B3 Control and Worker extension; synchronous offline vLLM inference',
        qualification='observation study, does not change product registration')
    def save():
        (ROOT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    save();llm=None;control=None
    try:
        llm=LLM(model='/model',dtype='bfloat16',quantization='ascend',tensor_parallel_size=2,
            distributed_executor_backend='mp',enforce_eager=True,enable_prefix_caching=False,
            async_scheduling=False,enable_chunked_prefill=True,max_num_batched_tokens=1024,
            max_model_len=1024,max_num_seqs=1,gpu_memory_utilization=.8,seed=42,
            speculative_config=None,kv_transfer_config=None,trust_remote_code=True,
            worker_extension_cls='demoncat.runtime.vllm_ascend.worker_extension.b3_extension.B3Extension',
            limit_mm_per_prompt={'image':0,'video':0})
        prompt=json.loads(Path('/tool/request.json').read_text())['prompt'];report['prompt']=prompt
        sampling=SamplingParams(temperature=0,seed=42,max_tokens=8,logprobs=5,ignore_eos=True)
        def run(stage,capture=False):
            started=time.monotonic();opts=dict(stage=stage,capture=capture)
            llm.collective_rpc(rpc,args=('begin',opts))
            result=llm.generate([prompt],sampling,use_tqdm=False)
            ranks=llm.collective_rpc(rpc,args=('end',opts))
            outputs=[dict(request_id=x.request_id,text=x.outputs[0].text,token_ids=x.outputs[0].token_ids,
                finish_reason=x.outputs[0].finish_reason,top5=[{str(k):dict(logprob=v.logprob,rank=v.rank,decoded_token=v.decoded_token) for k,v in p.items()} for p in x.outputs[0].logprobs]) for x in result]
            row=dict(stage=stage,capture=capture,seconds=time.monotonic()-started,outputs=outputs,ranks=ranks)
            report['runs'].append(row);save();print(json.dumps({'stage':stage,'seconds':row['seconds'],'text':outputs[0]['text']},ensure_ascii=False),flush=True)
            return row
        report['observer']=llm.collective_rpc(rpc,args=('observer_init',))
        run('observer_prime',True)
        async def crpc(action,payload):return llm.collective_rpc('demoncat_b3',args=(action,payload))
        async def no_pause():raise RuntimeError('ROW7_TRANSIENT_MUST_NOT_PAUSE')
        control=Control(crpc,no_pause,no_pause,members=(0,1),mode='daily')
        report['bootstrap']=await control.bootstrap();save()
        m=await control.command('measurement',{'enabled':True});assert m['exit_code']==0
        previous=None
        def sig(row):return [r['logits_sha256'] for r in row['ranks']]
        for i in range(4):
            b=run('baseline_plain_'+str(i))
            if previous is not None and sig(previous)==sig(b):break
            previous=b
        else:raise RuntimeError('BASELINE_NOT_STABLE')
        cb=run('baseline',True);assert sig(cb)==sig(b),'OBSERVER_BASELINE_CHANGED'
        report['enable']=await control.command('enable',{'name':NAME,'owner':'row7-msprobe-20261208'});save()
        assert report['enable']['exit_code']==0,report['enable']
        f=run('fault_plain');cf=run('fault',True)
        assert sig(f)==sig(cf),'OBSERVER_FAULT_CHANGED'
        for rank in cf['ranks']:
            status=rank['status'];assert not status['failure'] and not status['audit']['recovery_required']
            assert status['targets'] and all(t['applied']>0 and t['consumed']>0 and t['failed']==0 for t in status['targets']),status
        report['clean']=await control.command('clean');save();assert report['clean']['exit_code']==0
        off=run('restored',True);assert sig(off)==sig(b),'RECOVERY_LOGITS_NOT_EXACT'
        report['audit']=await control.command('audit')
        assert report['audit']['exit_code']==0
        for row in report['audit']['ranks']:
            a=row['value'];assert a['owner'] is None and not a['recovery_required']
            assert all(a[k]==0 for k in ['active_hooks','kv_leases','method_pins','snapshots','native_regions','pending'])
        for row in [cb,cf,off]:
            for rank in row['ranks']:assert len(rank['capture']['windows'])==8,rank['capture']
        report.update(status='PASSED',observer_transparent=True,recovery_logits_exact=True,
            fault_logits_changed=sig(f)!=sig(b),answer_changed=f['outputs'][0]['token_ids']!=b['outputs'][0]['token_ids'])
        assert report['fault_logits_changed'],'NO_FAULT_EFFECT'
        save()
    except BaseException:
        report.update(status='FAILED',error=traceback.format_exc());save();print(report['error'],flush=True)
        if control is not None and control.active is not None:
            try:report['failure_cleanup']=await control.command('clean');save()
            except BaseException:pass
        raise
    finally:
        if llm is not None:llm.llm_engine.engine_core.shutdown()
if __name__=='__main__':asyncio.run(main())
