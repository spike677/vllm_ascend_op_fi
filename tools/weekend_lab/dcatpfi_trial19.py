"""Offline D032 Qwen4 A2 development trial. No service port, RPC server or qualification."""
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import secrets
import time

from fault_injection.b3.quant_squeeze import Squeeze
from fault_injection.b3.quant_squeeze_v2 import SqueezeV2,require
from fault_injection.b3.readonly_v2_rows import is_v2

SITE='language_model.model.layers.3.self_attn.qkv_proj'
ROOT=Path('/evidence')
DIST='dcatpfi-d032-trial'
MODES=(('control',1),('requant_scale',64),('outlier',64),('shared_int8',1),('shared_7',1),
       ('transfer_only',64),('requant_scale',64))


FOCUSED=(('control',1),('requant_scale',64),('requant_scale',64),('transfer_only',64))


def sha(raw):return hashlib.sha256(raw).hexdigest()


def saved(name,data):
    with (ROOT/(name+'.json')).open('x') as stream:
        json.dump(data,stream,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)
    print(name,flush=True)


def verify_imports():
    import sys
    dist=md.distribution(DIST)
    manifest=json.loads(Path('/trial/modules.json').read_bytes())
    loaded={}
    for module in ('fault_injection','fault_injection.b3.quant_squeeze','fault_injection.b3.quant_squeeze_v2',
                   'fault_injection.b3.quant_squeeze_join','fault_injection.b3.quant_squeeze_evidence',
                   'fault_injection.b3.quant','fault_injection.b3.readonly_v2_rows',
                   'fault_injection.b3.primitives','dcatpfi_trial19'):
        import importlib
        mod=importlib.import_module(module)
        p=Path(mod.__file__).resolve()
        key=p.relative_to(Path(dist.locate_file('')).resolve()).as_posix()
        require(p.parts[1]!='trial' and sha(p.read_bytes())==manifest[key],'D032_IMPORT')
        loaded[module]=dict(path=str(p),sha256=manifest[key])
    return dict(package=dist.version,loaded=loaded,manifest=sha(Path('/trial/modules.json').read_bytes()))


def fingerprint(target):
    """Logical bytes of the selected read-only operands. Never cast NZ in place."""
    import torch
    def record(t):
        raw=t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        require(len(raw)==t.numel()*t.element_size(),'D032_BYTES')
        return dict(shape=list(t.shape),dtype=str(t.dtype),nbytes=len(raw),sha256=sha(raw))
    return dict(weight=record(target.weight),scale=record(target.weight_scale))


def assert_same_snapshot(before,after):
    require(len(before)==len(after)==2 and [x['rank'] for x in before]==[0,1]
            and all(x['idle'] for x in before) and before==after,'D032_TARGET_DRIFT')


def choose(runner):
    import torch,torch_npu
    obj=runner.model.get_submodule(SITE)
    config=runner.vllm_config
    require(is_v2(runner) and config.model_config.enforce_eager,'D032_RUNNER_EAGER')
    require(not config.parallel_config.enable_expert_parallel and config.parallel_config.tensor_parallel_size==2
            and config.parallel_config.data_parallel_size==config.parallel_config.pipeline_parallel_size==1,'D032_GROUP')
    require(not getattr(config,'kv_transfer_config',None) and not getattr(config,'speculative_config',None)
            and not getattr(config,'lora_config',None),'D032_SPECIAL_PATH')
    require(type(obj.quant_method.quant_method).__name__=='AscendW8A8DynamicLinearMethod','D032_METHOD')
    w,s=obj.weight,obj.weight_scale
    require(w.dtype==torch.int8 and torch_npu.get_npu_format(w)==29 and s.dtype==torch.bfloat16
            and torch.isfinite(s).all().item(),'D032_DTYPE')
    cfg=config.model_config.hf_text_config
    heads=int(getattr(obj,'total_num_heads',cfg.num_attention_heads))
    kv=int(getattr(obj,'total_num_kv_heads',cfg.num_key_value_heads))
    dim=int(getattr(obj,'head_size',getattr(cfg,'head_dim',cfg.hidden_size//heads)))
    widths=[heads//2*dim,max(1,kv//2)*dim,max(1,kv//2)*dim]
    require(heads%2==0 and (kv%2==0 or kv==1) and list(obj.output_partition_sizes) in (widths,[sum(widths)]) and
            list(w.shape)==[cfg.hidden_size,sum(widths)]==[2048,4608] and s.shape==(sum(widths),),'D032_SEGMENTS')
    for t in (w,s):
        require(t.is_contiguous() and not t.requires_grad and not t.storage_offset() and
                t.untyped_storage().nbytes()==t.numel()*t.element_size(),'D032_LAYOUT')
        require(sum(p.untyped_storage().data_ptr()==t.untyped_storage().data_ptr()
                    for _,p in runner.model.named_parameters(remove_duplicate=False))==1,'D032_ALIAS')
    return obj,widths


class Probe:
    def trial19(self,act,owner,mode,gain,expected):
        import torch,torch_npu
        from vllm.distributed.parallel_state import get_tp_group
        rank=int(self.rank)
        try:
            require(os.environ.get('DCAT_D032_ISOLATED')=='offline-tp2' and
                    not os.environ.get('VLLM_SERVER_DEV_MODE') and Path('/trial/modules.json').is_file(),'D032_ONLY')
            with torch.inference_mode():
                runner=self.model_runner
                cfg=runner.vllm_config
                tp=get_tp_group()
                require(list(tp.ranks)==[0,1] and int(tp.rank_in_group)==rank,'D032_RANKS')
                if not hasattr(self,'_d032_identity'):
                    m,widths=choose(runner)
                    self._d032_target=m
                    self._d032_identity=dict(rank=rank,pid=os.getpid(),boot=secrets.token_hex(12),
                        tp=list(tp.ranks),hardware=torch.npu.get_device_name(torch.npu.current_device()),
                        software=verify_imports(),site=SITE,widths=widths,weight=list(m.weight.shape),
                        scale=list(m.weight_scale.shape),runner=type(runner).__module__,
                        capacity=cfg.scheduler_config.max_num_seqs,eager=cfg.model_config.enforce_eager,
                        async_scheduling=cfg.scheduler_config.async_scheduling,
                        prefix=cfg.cache_config.enable_prefix_caching)
                identity=self._d032_identity
                require(runner.model.get_submodule(SITE) is self._d032_target,'D032_SITE_DRIFT')
                live=getattr(self,'_d032_active',None)
                if act=='identity':
                    return dict(rank=rank,identity=identity,idle=live is None)
                if act=='snapshot':
                    require(identity==expected[rank] and live is None,'D032_SNAPSHOT_STATE')
                    torch.npu.synchronize()
                    target,widths=choose(runner)
                    require(widths==identity['widths'] and target is self._d032_target,'D032_TARGET_DRIFT')
                    return dict(rank=rank,idle=True,**fingerprint(target))
                require(identity==expected[rank] and owner and (mode,gain) in MODES,'D032_IDENTITY')
                torch.npu.synchronize()
                if act=='open':
                    require(live is None,'D032_BUSY')
                    live=SqueezeV2(runner,self._d032_target,torch_npu,Squeeze(mode,gain),measure=True)
                    self._d032_owner=owner
                    self._d032_active=live
                    live.attach()
                elif act=='close' and live is None:
                    return dict(rank=rank,idle=True,unmodified=True)
                else:
                    require(live and owner==self._d032_owner and live.spec==Squeeze(mode,gain),'D032_OWNER')
                    require(act in ('read','close'),'D032_ACTION')
                    if act=='close':
                        live.detach()
                        torch.npu.synchronize()
                        del self._d032_active,self._d032_owner
                return dict(rank=rank,**live.report())
        except Exception as exc:
            return dict(rank=rank,error=type(exc).__name__+' '+str(exc)[:190])


def model_args(prefix):
    return dict(model='/model',tensor_parallel_size=2,distributed_executor_backend='mp',
        dtype='bfloat16',quantization='ascend',enforce_eager=True,enable_prefix_caching=prefix,
        max_model_len=8192,max_num_seqs=8,max_num_batched_tokens=8192,seed=42,
        language_model_only=True,limit_mm_per_prompt={'image':0,'video':0},gpu_memory_utilization=0.8,
        trust_remote_code=True,worker_extension_cls='dcatpfi_trial19.Probe')


def trial(prefix=False, *, followup=False):
    from vllm import LLM,SamplingParams
    params=model_args(prefix)
    saved('setup',dict(args=params,imports=verify_imports(),qualification_granted=False))
    llm=LLM(**params)
    prompts=json.loads(Path('/trial/prompts.json').read_bytes())['prompt']
    # Long and short inputs, all public test phrases from the reviewed sample.
    probes={'one':prompts[:1],'two':[prompts[0],prompts[-1]],'eight':prompts,
            'mix':[prompts[1],(prompts[-1]+' ')*6+prompts[2]]}
    def infer(name,batch):
        result=llm.generate(batch,SamplingParams(temperature=0,seed=42,max_tokens=4,
                            ignore_eos=True,logprobs=5),use_tqdm=False)
        require(len(result)==len(batch),'D032_NUM_OUTPUTS')
        rows=[]
        for expected,out in zip(batch,result):
            c,=out.outputs
            require(out.finished and out.prompt==expected and len(c.token_ids)==4,'D032_INFERENCE')
            rows.append(dict(tokens=list(c.token_ids),text=c.text,prompt_tokens=len(out.prompt_token_ids),
                       cached=getattr(out,'num_cached_tokens',None),finish=c.finish_reason,
                       logprobs=[{str(k):float(v.logprob) for k,v in d.items()} for d in c.logprobs]))
        saved(name,rows)
        return [r['tokens'] for r in rows]
    def drain():
        require(not llm.llm_engine.has_unfinished_requests(),'D032_RUNNING')
        if prefix:require(llm.reset_prefix_cache(reset_running_requests=False,reset_connector=False) is True,'D032_CACHE')
    def rpc(name,act):
        ret=llm.collective_rpc('trial19',timeout=140,args=(act,owner,mode,gain,expected))
        ret.sort(key=lambda a:a['rank'])
        saved(name,ret)
        require([r['rank'] for r in ret]==[0,1] and not any('error' in v for v in ret),'D032_RPC_'+name)
        return ret
    owner,mode,gain,expected=None,None,None,None
    infer('warmup',probes['one'])
    drain()
    first=rpc('initial','identity')
    expected=[r['identity'] for r in first]
    require(all(r['idle'] for r in first) and all(w['prefix']==prefix and w['capacity']>=len(prompts)
            and w['software']==expected[0]['software'] for w in expected),'D032_INITIAL')
    gold={n:infer('baseline-'+n,batch) for n,batch in probes.items()}
    def repeat_b8(label,number):
        # Keep all mismatches, including any seen before the first write.
        samples=[]
        for index in range(number):
            rows=infer(label+'-'+str(index),probes['eight'])
            samples.append([k for k,(a,b) in enumerate(zip(rows,gold['eight'])) if a!=b])
        drain()
        saved(label+'-diff',dict(different_indices=samples,total=number,reference='baseline-eight'))
    if followup:
        drain()
        original=rpc('target-initial','snapshot')
        repeat_b8('untouched',10)
        assert_same_snapshot(original,rpc('target-warmed','snapshot'))
    results=[]
    for index,(mode,gain) in enumerate(FOCUSED if followup else MODES):
        key=str(index)+'-'+mode
        owner=secrets.token_hex(16)
        drain()
        require(rpc(key+'-before','identity')==first,'D032_BOOT')
        try:
            start=time.monotonic()
            opened=rpc(key+'-open','open')
            elapsed=time.monotonic()-start
            require(all(not x['idle'] and x['pins']==4 for x in opened),'D032_INCOMPLETE')
            delta={}
            for n,batch in probes.items():
                tokens=infer(key+'-fault-'+n,batch)
                delta[n]=sum(x!=y for x,y in zip(tokens,gold[n]))
                report=rpc(key+'-read-'+n,'read')
                for r in report:
                    require(not r['first_failure'] and not r['missing'] and not r['rejected']
                            and r['steps']==r['attempts']['consumed']>0,'D032_CONSUMER')
                require(report[0]['membership_sha256']==report[1]['membership_sha256'],'D032_RANK_ORDER')
        finally:
            drain()
            start=time.monotonic()
            closed=rpc(key+'-close','close')
            closing=time.monotonic()-start
            require(all(x['idle'] for x in closed) and rpc(key+'-after','identity')==first,'D032_RESTORE')
        if followup:assert_same_snapshot(original,rpc(key+'-target','snapshot'))
        off={n:infer(key+'-off-'+n,batch) for n,batch in probes.items()}
        recovered={n:off[n]==gold[n] for n in gold}
        item=dict(name=key,mode=mode,gain=gain,changed=delta,restored=recovered,
            seconds_open=elapsed,seconds_close=closing,ranks=[{k:w[k] for k in
            ('rank','steps','readers','attempts','skipped','batches','missing','rejected','idle')} for w in closed])
        saved(key+'-summary',item)
        if followup:
            if mode=='transfer_only' or not all(recovered.values()):
                repeat_b8(key+'-repeat',5)
            drain()
            assert_same_snapshot(original,rpc(key+'-final','snapshot'))
            require(rpc(key+'-audit','identity')==first,'D032_AUDIT')
        require(all(recovered.values()),'D032_OFF_TOKEN_DRIFT')
        for row in closed:
            require(row['attempts']['hits']>1 if mode!='control' else row['attempts']['hits']==0,'D032_HITS')
            require(any(k.startswith('8-') for k in row['batches']),'D032_B8_NOT_TRIGGERED')
        results.append(item)
    saved('completed',dict(status='DONE',cycles=results,qualification_granted=False))


if __name__=='__main__':
    import sys
    if sys.argv[1:] == ['--imports']:
        import torch,torch_npu,vllm
        from vllm.engine.arg_utils import EngineArgs
        args=EngineArgs(**model_args(False))
        require(args.max_num_seqs==8 and args.enforce_eager,'D032_ARGS')
        saved('precheck',dict(software=verify_imports(),capacity=args.max_num_seqs,devices_used=False,
                               model_loaded=False,qualification_granted=False))
    elif sys.argv[1:]==['--offline']:
        trial()
    elif sys.argv[1:]==['--followup']:
        trial(followup=True)
    else:raise SystemExit('usage: --imports | --offline | --followup')
