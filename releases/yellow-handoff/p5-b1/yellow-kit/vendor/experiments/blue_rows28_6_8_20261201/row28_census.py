"""Read-only B1/B8 baseline and same-QKV native FIA counterfactual. No injection."""
import ctypes
import hashlib
import inspect
import json
import os
import traceback
from pathlib import Path


def rpc(worker, action, options=None):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    options = options or {}
    root = Path('/evidence')
    def digest(t):
        c = t.detach().contiguous().cpu()
        return hashlib.sha256(c.view(torch.uint8).numpy().tobytes()).hexdigest()
    def describe(t):
        return dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype),
                    sha256=digest(t), finite=bool(torch.isfinite(t).all()))
    runner = worker.model_runner
    if action == 'install':
        assert not hasattr(worker, '_blue28_census')
        lib = ctypes.CDLL('/evidence/liblaunch.so')
        lib.blue_row28_capture_active.argtypes = [ctypes.c_int]
        lib.blue_row28_capture_count.restype = ctypes.c_ulonglong
        state = dict(rank=worker.rank, pid=os.getpid(), sources={}, phases={}, phase=None)
        patches = []
        def source(obj):
            path = inspect.getsourcefile(obj)
            return dict(file=path, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                        source=inspect.getsource(obj))
        for name, module in runner.model.named_modules():
            impl = getattr(module, 'impl', None)
            if type(impl).__name__ != 'AscendAttentionBackendImpl':
                continue
            assert 'forward_impl' not in vars(impl), 'FOREIGN_ATTENTION_WRAPPER'
            original = impl.forward_impl
            state['sources'].setdefault('attention', source(type(impl)))
            def forward(*args, _original=original, _name=name, **kwargs):
                phase = state['phase']
                if phase is None:
                    return _original(*args, **kwargs)
                entry = state['phases'][phase]
                class Observe(TorchDispatchMode):
                    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                        kwargs = kwargs or {}
                        if 'npu_fused_infer_attention_score' not in func._schema.name:
                            return func(*args, **kwargs)
                        a = {s.name:v for s,v in zip(func._schema.arguments, args)}
                        a.update(kwargs)
                        query, key, value = (a[k] for k in ('query','key','value'))
                        row = dict(layer=_name, step=entry['step'], request_ids=list(runner.input_batch.req_ids),
                                   arguments={k:v for k,v in a.items() if not isinstance(v, torch.Tensor)},
                                   q=describe(query), k=describe(key), v=describe(value))
                        before = lib.blue_row28_capture_count()
                        lib.blue_row28_capture_active(1)
                        try:
                            result = func(*args, **kwargs)
                        finally:
                            lib.blue_row28_capture_active(0)
                        row['native_serial_range'] = [before, lib.blue_row28_capture_count()]
                        row['output'] = describe(result[0])
                        # The control changes only batch geometry. Each isolated sequence
                        # gets exactly the same Q/K/V and causal mask, never duplicate keys.
                        lengths = a.get('actual_seq_lengths')
                        if (a.get('input_layout') == 'TND' and a.get('block_table') is None
                                and lengths == [query.shape[0]] and key.shape[0] == query.shape[0]
                                and _name.endswith(('layers.3.self_attn.attn','layers.7.self_attn.attn'))):
                            b = dict(a)
                            for field in ('query','key','value'):
                                b[field] = a[field].repeat(8,1,1).contiguous()
                            ends = [query.shape[0]*(i+1) for i in range(8)]
                            b.update(actual_seq_lengths=ends, actual_seq_lengths_kv=ends)
                            start = lib.blue_row28_capture_count()
                            lib.blue_row28_capture_active(1)
                            try:
                                paired = func(**b)
                            finally:
                                lib.blue_row28_capture_active(0)
                            compare = paired[0][:query.shape[0]]
                            delta = result[0].float()-compare.float()
                            row['paired_b8'] = dict(native_serial_range=[start,lib.blue_row28_capture_count()],
                                query_keys_identical=True, per_sequence_key_set_unchanged=True,
                                output=describe(compare), changed_elements=int((result[0]!=compare).sum()),
                                max_abs=float(delta.abs().max()) if bool(torch.isfinite(delta).all()) else None, source_batch=1, control_batch=8)
                            artifact = f'pair-{worker.rank}-{phase}-{len(entry["fia"])}.pt'
                            torch.save(dict(q=query.detach().cpu(),k=key.detach().cpu(),v=value.detach().cpu(),
                                            original=result[0].detach().cpu(),batch8=compare.detach().cpu()),root/artifact)
                            row['paired_b8']['artifact'] = artifact
                        entry['fia'].append(row)
                        return result
                with Observe():
                    return _original(*args, **kwargs)
            impl.forward_impl = forward
            patches.append((impl,'forward_impl',forward))
        assert len(patches) == 16, 'FULL_ATTENTION_SITE_COUNT_CHANGED'
        assert 'execute_model' not in vars(runner), 'FOREIGN_RUNNER_WRAPPER'
        execute = runner.execute_model
        def run(scheduler,*args,**kwargs):
            phase = state['phase']
            if phase is not None:
                e=state['phases'][phase];e['step']+=1
                e['schedules'].append(dict(step=e['step'],tokens=dict(scheduler.num_scheduled_tokens)))
            return execute(scheduler,*args,**kwargs)
        runner.execute_model=run;patches.append((runner,'execute_model',run))
        model=runner.model
        assert 'compute_logits' not in vars(model), 'FOREIGN_LOGITS_WRAPPER'
        logits=model.compute_logits
        def compute(*args,**kwargs):
            out=logits(*args,**kwargs)
            phase=state['phase']
            if phase is not None and isinstance(out,torch.Tensor):
                e=state['phases'][phase];path=f'logits-{worker.rank}-{phase}-{len(e["logits"])}.pt'
                torch.save(out.detach().cpu(),root/path)
                e['logits'].append(dict(request_ids=list(runner.input_batch.req_ids),tensor=describe(out),
                                       row_sha=[digest(x) for x in out],artifact=path))
            return out
        model.compute_logits=compute;patches.append((model,'compute_logits',compute))
        worker._blue28_census=(state,patches)
        return dict(rank=worker.rank,pid=os.getpid(),full_attention_sites=16)
    state, patches = worker._blue28_census
    if action=='phase':
        phase=options['name'];assert phase not in state['phases']
        state['phase']=phase
        state['phases'][phase]=dict(step=-1,schedules=[],fia=[],logits=[])
        return dict(rank=worker.rank,phase=phase)
    if action=='snapshot':
        return dict(rank=worker.rank,pid=os.getpid(),phase=state['phase'],data=state['phases'][state['phase']])
    if action=='remove':
        state['phase']=None
        for obj,name,wrapper in reversed(patches):
            assert vars(obj).get(name) is wrapper,'OBSERVATION_OWNER_CHANGED'
            delattr(obj,name)
        torch.npu.synchronize();state['hooks_removed']=True
        del worker._blue28_census
        return state
    raise ValueError('UNKNOWN_READONLY_ACTION')


def main():
    from vllm import LLM, SamplingParams
    r=dict(status='STARTED',purpose='ROW28_NO_INJECTION_BASELINE_AND_NATIVE_BATCH_CONTROL',qualification_granted=False,shapes={})
    path=Path('/evidence/report.json');llm=None
    def save():path.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    try:
        llm=LLM(model='/model',dtype='bfloat16',quantization='ascend',tensor_parallel_size=2,
                distributed_executor_backend='mp',enforce_eager=True,enable_prefix_caching=False,
                async_scheduling=False,enable_chunked_prefill=True,max_model_len=1024,
                max_num_batched_tokens=8192,max_num_seqs=8,block_size=128,gpu_memory_utilization=.8,
                seed=42,trust_remote_code=True,limit_mm_per_prompt={'image':0,'video':0})
        r['install']=llm.collective_rpc(rpc,args=('install',))
        tokens=llm.get_tokenizer().encode('Read the following sequence of integers and explain its order: '+', '.join(str(x) for x in range(1,2000)))
        for length in [192,384,768]:
            shape=r['shapes'][str(length)]={}
            prompt=dict(prompt_token_ids=tokens[:length])
            for batch in [1,8]:
                phases=shape[str(batch)]=[];previous=None
                for attempt in range(6):
                    name=f's{length}-b{batch}-r{attempt}'
                    llm.collective_rpc(rpc,args=('phase',dict(name=name)))
                    result=llm.generate([prompt for _ in range(batch)],SamplingParams(temperature=0,seed=42,max_tokens=1,ignore_eos=True,logprobs=5),use_tqdm=False)
                    snapshot=llm.collective_rpc(rpc,args=('snapshot',))
                    summary=dict(name=name,requests=[dict(request_id=x.request_id,prompt_tokens=len(x.prompt_token_ids),token_ids=x.outputs[0].token_ids,text=x.outputs[0].text) for x in result],ranks=snapshot)
                    phases.append(summary);save()
                    signatures=[[l['row_sha'] for l in s['data']['logits']] for s in snapshot]
                    finite=all(l['tensor']['finite'] for s in snapshot for l in s['data']['logits'])
                    assert all(s['data']['logits'] for s in snapshot),'LOGITS_NOT_OBSERVED_EACH_RANK'
                    if finite and previous==signatures:
                        summary['two_consecutive_finite_exact']=True;break
                    previous=signatures if finite else None
                else:raise RuntimeError(f'BASELINE_UNSTABLE:{length}:{batch}')
        r['ranks']=llm.collective_rpc(rpc,args=('remove',));r['status']='OBSERVED_NOT_ACCEPTED'
    except BaseException:
        r.update(status='FAILED',error=traceback.format_exc());raise
    finally:
        save()
        if llm is not None:llm.llm_engine.engine_core.shutdown()


if __name__=='__main__':main()
