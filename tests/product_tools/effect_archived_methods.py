"""Exercise installed effects with the archived Runner/Sampler methods.
Pass in the developer's existing, trusted review21 replay fixture. No server.
"""
from types import SimpleNamespace as NS

import numpy as np
import torch

from test_effect_sampling import NAMES, V1, V2, hook, scores


def exercise(factory, stack, api, padded):
    runner=factory(stack,api,padded=padded)
    s=runner.sampler
    observed=[]
    generator=torch.Generator().manual_seed(123)

    def draw(z,t):
        random=torch.multinomial(z.softmax(-1),1,generator=generator)[:,0]
        return torch.where(t==0,z.argmax(-1),random)

    def process(z,*_):
        observed.append(z.clone())
        z=z.clone()
        z[:,6]=-torch.inf
        return z

    env=s.sample.__func__.__globals__
    env.update(torch=torch)
    if api=='MRv2':
        fixture=V2()
        runner.num_speculative_steps=0
        runner.decode_query_len=s.num_speculative_tokens=1
        s.req_states=fixture.sampler.req_states
        # Replay runner registration as well as score dispatch.
        s.add_request=fixture.sampler.add_request
        b=fixture.batch
        idx=torch.tensor(b.local)
        b.idx_mapping_np=np.array(b.local)
        b.num_reqs=2
        b.positions=torch.tensor(b.p)
        b.logits_indices=b.input_ids=torch.arange(2)
        b.seq_lens=b.seq_lens_cpu_upper_bound=b.positions+1
        b.idx_mapping=b.expanded_idx_mapping=idx
        b.expanded_local_pos=torch.zeros_like(idx)
        b.cu_num_logits=torch.arange(3)
        b.cu_num_logits_np=np.arange(3)
        env.update(get_num_sampled_and_rejected=lambda o,*_:(o,torch.zeros_like(o)),
                   gumbel_sample=lambda z,slots,t,*a,**k:draw(z,t[slots]),
                   compute_topk_scores=lambda z,*a,**k:z.log_softmax(-1))
        s.get_logprobs_dims=lambda *_:(2,0)
        s.logprob_token_ids_state=None
        s.logits_processors=[NS(apply=process)]
        s.needs_logits_processing=np.ones(3,dtype=bool)
        def take(x,temperatures):
            t=torch.zeros(3)
            t[idx]=temperatures
            s.sampling_states=NS(temperature=NS(gpu=t),seeds=NS(gpu=None),
                get_top_k_top_p=lambda *args:(None,None,False) if len(args)==3 else (None,None),
                apply_temperature=lambda *args:None, apply_min_p=lambda *args:None)
            result=runner.sample(x,b,None)[0]
            assert torch.equal(result.logprobs_tensors,x.log_softmax(-1))
            return result.sampled_token_ids
    else:
        fixture=V1()
        runner.input_batch=b=fixture.input_batch
        b.num_reqs=2
        b.update_async_output_token_ids=lambda:None
        runner.requests=fixture.requests
        runner.num_discarded_requests=0
        runner.discard_request_indices=NS(np=np.array([],dtype=int))
        s.greedy_sample=lambda z:z.argmax(-1)
        s.compute_logprobs=lambda z:z.log_softmax(-1)
        env.update(LogprobsTensors=lambda _,p,x:p)
        s.apply_temperature=lambda z,t,*a:z
        s.topk_topp_sampler=lambda z,*a:(draw(z,torch.ones(len(z))),None)
        def take(x,temperatures):
            b.sampling_metadata=NS(max_num_logprobs=-1,logprob_token_ids=None,
                allowed_token_ids_mask=None,bad_words_token_ids={},no_penalties=True,
                output_token_ids=[],logitsprocs=NS(non_argmax_invariant=[NS(apply=process)],
                argmax_invariant=[]),thinking_budget_state_holder=None,
                all_greedy=bool((temperatures==0).all()),all_random=bool((temperatures>0).all()),
                temperature=temperatures,generators={},top_k=None,top_p=None)
            result=runner._sample(torch.cat([x,torch.zeros_like(x)]) if padded else x,None)
            assert torch.equal(result.logprobs_tensors,x.log_softmax(-1))
            return result.sampled_token_ids

    # Exercise both endpoints of each on/off transition in the same Runner.
    methods=(s.sample,runner.sample if api=='MRv2' else runner._sample)
    report={}
    for name in NAMES:
        h=hook(runner,name)
        for pair in ((0.,0.),(1.,1.),(0.,1.)):
            t=torch.tensor(pair)
            x=scores()
            x[:,7]=-30.
            raw=x.clone()
            start=len(observed)
            base=take(x,t)
            h.attach()
            if api=='MRv2':
                for k in b.local:
                    s.add_request(k,NS(stop_token_ids=[]))
            changed=take(x,t)
            assert not h.reason,h.reason
            h.detach()
            clean=take(x,t)
            assert torch.equal(x,raw) and len(observed)==start+3
            assert all(5 not in out and 6 not in out for out in (base,changed,clean))
            if not any(pair):
                assert torch.equal(base,clean)
                if name==NAMES[0]:
                    assert not torch.equal(base,changed)
            assert methods==(s.sample, runner.sample if api=='MRv2' else runner._sample)
        assert h.counts['calls']==3 and h.counts['changed']==6
        report[name]=dict(h.counts)
    return dict(stack=stack,api=api,padded=padded,operations=report,
                raw_logprobs_unchanged=True, processor_calls=len(observed))


def replay(factory):
    return [exercise(factory,stack,api,padded)
            for stack in ('q2','q3','v2','v3')
            for api in (('MRv2',) if stack.startswith('q') else ('MRv1','MRv2'))
            for padded in (False,True)]


def rpc_replay(archive, root, stack):
    """Replay the actual archived route + DPLB client. No socket or live server."""
    import ast
    import asyncio
    import json
    import os
    from unittest.mock import patch
    from dcatpfi_tools import effect_client as client
    from test_effect_client import Native

    location=root/'review19'/('q4' if stack.startswith('q') else 'v41')
    route=location/'vllm/entrypoints/serve/dev/rpc/api_router.py'
    node=next(n for n in ast.parse(route.read_bytes()).body if getattr(n,'name',None)=='collective_rpc')
    node.decorator_list=[]
    engine=root/'engine-check-52'/stack/'vllm/v1/engine/core_client.py'
    extract=archive['extract']
    methods=extract(engine,'AsyncMPClient','collective_rpc_async call_utility_all_async',
                    dict(asyncio=asyncio))
    methods.update(extract(engine,'DPLBAsyncMPClient','call_utility_async',dict(asyncio=asyncio)))
    fake=Native(((3,1),(0,2)))
    records=[]
    async def transport(self,what,method,timeout,args,kwargs,*,engine):
        assert what=='collective_rpc' and method=='dcat_effect' and timeout==30
        assert len(args)==1 and isinstance(args[0],str)
        msg=json.loads(args[0])
        records.append((msg['action'],engine))
        return [fake.call(w,msg) for w in fake.workers[2*engine:2*engine+2]]
    methods['_call_utility_async']=transport
    endpoint=type('Replay',(),methods)()
    endpoint.core_engines=(0,1)
    provided=extract(engine.with_name('async_llm.py'),'AsyncLLM','collective_rpc',{})
    llm=type('Engine',(),provided)()
    llm.engine_core=endpoint
    env=dict(engine_client=lambda request:llm,JSONResponse=lambda content:content,json=json)
    exec('from __future__ import annotations\n'+ast.unparse(node),env)
    loop=archive['CPULoop']()
    class Connection:
        def __init__(self,host,port,timeout):
            assert host=='127.0.0.1' and port==1234
        def request(self,verb,path,body=None,headers=None):
            if verb=='GET':
                assert path=='/v1/models'
                self.data=dict(data=[dict(id='model')])
            else:
                assert verb=='POST' and path=='/collective_rpc'
                async def read():
                    return json.loads(body)
                self.data=loop.run_until_complete(env['collective_rpc'](NS(json=read)))
        def getresponse(self):
            return NS(status=200,read=lambda size:json.dumps(self.data).encode())
        def close(self):
            pass
    try:
        with patch.dict(os.environ,{'VLLM_SERVER_DEV_MODE':'1'},clear=True), patch.object(
                client.http.client,'HTTPConnection',Connection):
            target=dict(model='model',port=1234)
            from tempfile import TemporaryDirectory
            from pathlib import Path
            with TemporaryDirectory() as folder:
                path=Path(folder)/'record.json'
                def send(op):
                    ret=client._run(target,op,NAMES[0],'high',path)
                    assert ret['confirmation']=='first_group_only',ret
                    return ret
                # Replay the actual DP fan-out and first-group return. No
                # prepare may reach either engine on a diagnostic refusal.
                for w in fake.workers:
                    w.vllm_config.speculative_config=object()
                refused=client._run(target,'inject','effect.nan','high',path)
                assert refused['stage']=='preflight' and not path.exists()
                assert refused['reason']==['EFFECT_DECODING_MODE']*2
                for w in fake.workers:
                    assert w._dcat_effect_state.phase=='idle' and w._dcat_effect_state.hook is None
                    w.vllm_config.speculative_config=None
                send('inject')
                # Only one DP group has input. Show that its counters are invisible.
                for w in fake.workers[2:]:
                    assert w.model_runner._sample(scores()).tolist()==[4,2]
                q=send('query')
                assert all(not w['counters'] for w in q['workers'])
                hidden=fake.workers[-1]._dcat_effect_state.hook
                assert hidden.counts['changed']==2
                hidden.pending=1
                first=send('clean')
                assert hidden.bound() and first['phase']=='clean'
                hidden.pending=0
                last=send('clean')
                assert first['generation']==last['generation']
                assert all(w._dcat_effect_state.phase=='clean' for w in fake.workers)
                assert all(not vars(w.model_runner.sampler).get('sample') and
                           w.model_runner._sample(scores()).tolist()==[0,0] for w in fake.workers)
        sequence=['query','preflight','query','preflight','prepare','inject','query','clean','clean']
        assert len(records)==2*len(sequence)
        for engine_id in (0,1):
            assert [a for a,e in records if e==engine_id]==sequence
        return dict(stack=stack,engine_calls=len(records),first_group_only=True,
                    hidden_busy_observed=True,retry_generation_unchanged=True,all_detached=True)
    finally:
        loop.close()
