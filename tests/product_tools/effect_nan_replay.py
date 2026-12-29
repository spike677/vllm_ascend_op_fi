"""Replay actual Runner and sampler call sites. Reductions and token draws are CPU probes."""
import ast
import numpy as np
import torch
from types import SimpleNamespace as NS

from test_effect_nan import diagnostic
from test_effect_sampling import scores,V1,V2


def handoff(archive, stack):
    path=archive['root']/'review21'/stack/'vllm_ascend/worker/v1/model_runner.py'
    body=archive['method'](path,'NPUModelRunner','_bookkeeping_sync').body
    gate=next(x for x in body if isinstance(x,ast.If) and 'VLLM_COMPUTE_NANS_IN_LOGITS' in ast.unparse(x.test))
    source=ast.unparse(gate)

    def receive(self,sampler_output,logits,spec_decode_metadata):
        env=dict(self=self,logits=logits,num_nans=None,num_nans_in_logits={},
                 envs=NS(VLLM_COMPUTE_NANS_IN_LOGITS=self.sampler.compute_nans),
                 _count_nans_per_row=lambda x:x.isnan().sum(-1))
        exec(source,env)
        self.observed=logits
        return env['num_nans_in_logits'],env['num_nans']
    return receive


def test_runner(f,stack,api,padded):
    runner=f['build_runner'](stack,api,padded=padded)
    s=runner.sampler
    inner=s.sample
    env=s.sample.__func__.__globals__
    env.update(torch=torch,get_num_sampled_and_rejected=lambda o,*_:(o,torch.zeros_like(o)),
               get_num_nans=lambda z:z.isnan().sum(1),
               LogprobsTensors=lambda _,p,x:p)
    seen=[]
    def record(logits,*args):
        seen.append(logits)
        return torch.argmax(logits,1),None
    if api=='MRv2':
        fixture=V2()
        runner.num_speculative_steps=0
        runner.decode_query_len=s.num_speculative_tokens=1
        s.req_states=fixture.sampler.req_states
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
        s.logprob_token_ids_state=None
        s.sampling_states=NS()
        def take(x):
            return runner.sample(x,b,None)[0].num_nans
    else:
        fixture=V1()
        runner.input_batch=b=fixture.input_batch
        b.num_reqs=2
        b.update_async_output_token_ids=lambda:None
        runner.requests=fixture.requests
        runner.num_discarded_requests=0
        runner.discard_request_indices=NS(np=np.array([],dtype=int))
        runner.use_async_scheduling=True
        runner._bookkeeping_sync=handoff(f,stack).__get__(runner)
        b.sampling_metadata=NS(max_num_logprobs=None,logprob_token_ids=None,allowed_token_ids_mask=None,
            bad_words_token_ids={},no_penalties=True,output_token_ids=[],
            logitsprocs=NS(non_argmax_invariant=[],argmax_invariant=[]),thinking_budget_state_holder=None,
            all_greedy=True,all_random=False,temperature=None,generators={},top_k=None,top_p=None)
        def take(x):
            z=torch.cat((x,torch.zeros_like(x))) if padded else x
            out=runner._sample(z,None)
            answer=runner._bookkeeping_sync(out,z,None)[1]
            assert not z.isnan().any()
            return answer
    import functools
    @functools.wraps(inner)
    def probe(logits,*args,**kw):
        return record(logits)
    s.sample=probe
    x=scores()
    s.compute_nans=True
    assert not take(x).any()
    h=diagnostic(runner)
    h.attach()
    try:
        if api=='MRv2':
            for slot in b.local:
                s.add_request(slot,NS(stop_token_ids=[]))
        metric=take(x)
        assert metric.tolist()==[1,1],(metric,h.reason)
        assert seen[-1].isnan().sum().item()==2
        if api=='MRv1':
            assert runner.observed.shape==x.shape
        s.compute_nans=False
        assert take(x) is None
        assert not h.reason and h.counts['statistics_disabled']==1
        assert h.counts['decision_nans']==4 and h.counts['native_nans']==2
    finally:
        h.detach()
    s.compute_nans=True
    assert not take(x).any() and x.equal(scores())
    assert not h.pending and runner.sampler is s and s.sample is probe and len(seen)==4
    return dict(stack=stack,kind=api,padded=padded,counters=dict(h.counts),removed=True)


def verify(f):
    return [test_runner(f,stack,api,p) for stack in ('q2','q3','v2','v3')
            for api in (('MRv2',) if stack.startswith('q') else ('MRv1','MRv2'))
            for p in (False,True)]
