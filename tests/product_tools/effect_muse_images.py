"""Replay reviewed MRv2 methods with an installed wheel and CPU boundary doubles.

This uses the local four-image source inventory. No device, transport or
language result can be inferred from this test.
"""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import torch
from test_effect_muse import Run, Verifier, V2Sampler, register, scores, NAMES, attach

SIDE=Path('../../outputs').resolve()
sys.path.insert(0,str(SIDE/'muse-effects-next/dflash'))
from verify_bridge import SAM, REJ, G, A, method, Mask, sources


def check(row, data, special, name):
    seen=[]
    raw=[]
    def project(x):
        raw.append(x)
        return x
    def choose(x,*args):
        seen.append(x)
        return x.argmax(-1),x
    def reject(x,draft,proposals,*args,**kwargs):
        assert draft is runner.speculator.draft_logits and proposals is trial.proposals
        seen.append(x)
        # Deliberately return a verified prefix and a correction. The value
        # is supplied by the stand-in. This does not benchmark acceptance.
        return torch.tensor([[4,4,2,-1,-1,-1]]),torch.tensor([3])
    def pad(x,cap,*a,**kw):
        return torch.cat((x,x.new_zeros(cap-len(x))))
    env=dict(rejection_sample=reject,np=NS(any=bool),lmhead_tp_enable=lambda:special,
             lmhead_tp_pad_rows=pad,torch=torch)
    native=method(data,SAM,'Sampler','apply_sampling_params',env)
    ordinary=method(data,SAM,'Sampler','sample',env)
    verify=method(data,REJ,'RejectionSampler','_verify',env)
    legacy='verify_draft_sampled' in verify.__code__.co_varnames
    class Sampler(V2Sampler):
        sample=ordinary
        apply_sampling_params=native
        use_flashinfer=use_xpu_sampler=use_fp64_gumbel=False
        trace_replay_state=None
        _sample_random=staticmethod(choose)
        needs_logits_processing=may_mask_logits=Mask()
        sampling_states=NS(temperature=NS(gpu=None),seeds=NS(gpu=None),
            get_top_k_top_p=lambda *a:(None,None) if legacy else (None,None,False))
        def __call__(self,x,b):
            ids=torch.tensor([2])
            picked,_=self.sample(x,ids,ids,[2],torch.tensor([4]),torch.tensor([3]),torch.tensor([0]),[5])
            return NS(sampled_token_ids=picked[:,None],num_sampled=torch.tensor([1]),num_rejected=torch.tensor([0]))
    class Rejection(Verifier):
        _verify=verify
        synthetic_conditional_rates=None
        use_block_verification=False
        fly_window_size=fly_entropy_top_k=0
        fly_entropy_threshold=0.
        proposals=torch.tensor([3,4,4,4,4,4])
        def _watermarking_kwargs(self,*a):
            return {}
        def __call__(self,x,b,draft,*a):
            _,out,num=self._verify(x,draft,self.proposals,torch.arange(4,10),torch.tensor([0,6]),
                    torch.tensor([2]),[2],torch.full((6,),2),torch.arange(6),[10],
                    *([self.proposals] if legacy else []))
            return NS(sampled_token_ids=out,num_sampled=num,num_rejected=6-num)
    src=A if special else G
    runner_cls='NPUModelRunner' if special else 'GPUModelRunner'
    sample=method(data,src+'model_runner.py',runner_cls,'sample',env)
    runner=Run()
    runner.masked_token_ids=None
    runner.model=NS(compute_logits=project)
    runner.model_state=NS(compute_sample_logits=project,num_new_sampled_tokens_per_step=1)
    runner._lmhead_tp_max_num_logits=lambda:8
    runner.sample=sample.__get__(runner)
    runner.sampler=Sampler()
    trial=runner.rejection_sampler=Rejection()
    trial.sampler=runner.sampler
    stage=attach(runner,name)
    for width in (1,6):
        runner.batch=NS(req_ids=['a'],num_reqs=1,idx_mapping_np=[2],cu_num_logits_np=[0,width],
                        num_draft_tokens=width-1,logits_indices=torch.arange(width))
        register(runner)
        x=scores(width)
        x[:,7]=-3.
        runner.sample(x,runner.batch,None)
        assert stage.reason is None,stage.reason
        assert torch.equal(x,raw[-1][:width]) and len(seen)==len(raw)
        assert torch.equal(x[:,5],seen[-1][:,5]) and torch.equal(x[:,7],seen[-1][:,7])
        runner.sampler.req_states.all_token_ids.gpu[2,-1]=3
    assert stage.counts['eligible']==4 and stage.counts['verify_requests']==1
    assert stage.counts['accepted_drafts']==2 and stage.counts['calls']==2
    assert stage.counts['changed']==sum(int((y[:n]!=x[:n]).any(-1).sum())
                                        for n,x,y in zip((1,3),raw,seen,strict=True))
    stage.detach()
    assert not stage.hooks and not stage.stop_slots and not stage.pending
    return dict(effect=name,method=runner_cls,legacy_invalid_draft_ids=legacy,
                calls=len(seen),retained=stage.counts['eligible'],changed=stage.counts['changed'],
                native_score_consumer='rejection_sample double',unloaded=True)


def main():
    out=[]
    for row in json.loads((SIDE/'muse-adapter-review/dual-images.json').read_bytes())['runs']:
        data=sources(row,Path('D:/CodexArchives/framework-images'),SIDE/'.muse-v035-ref')
        tests=[check(row,data,mode,name) for mode in (False,True) for name in NAMES]
        out.append(dict(image=row['image_id'],version=row['image']['versions']['vllm-ascend'],
                        soc=row['image']['soc'],verified_source_hashes={k:row['image']['files'][k] for k in data},tests=tests))
    assert len(out)==4
    return out

def linear_check(data, special, spec_method, capacity, drafts, name):
    """Use the installed hook on the image's actual request chunking and verifier.
    The model, draft proposals, low-level kernels and returned prefix are doubles.
    """
    import numpy as np
    from dcatpfi_tools.effect_sampling import Sampling
    from test_effect_sampling import W

    assert 0<drafts<=capacity
    n=drafts+1
    retain=1+drafts//2
    # A normal request next to a speculative one. The native iterator must
    # split requests, never cut a candidate chain across two chunks.
    cu=np.array([0,n,n+1],np.int32)
    tokens=torch.tensor([3]+[4]*drafts+[4])
    pos=torch.tensor(list(range(4,4+n))+[2])
    cache=torch.arange(3*capacity*W,dtype=torch.float32).reshape(3,capacity,W)
    raw=scores(n+1)
    raw[:,7]=-3.
    before=raw.clone(),tokens.clone(),cache.clone()
    seen=[]
    raw_logprobs=[]
    def reject(x,draft,proposals,offsets,axis,idx,*args,**kwargs):
        slot=int(idx[0])
        assert idx.numel()==1 and draft is cache and offsets.tolist()==[0,len(x)]
        start=0 if slot==2 else n
        assert torch.equal(tokens[start:start+len(x)],proposals)
        assert torch.equal(pos[start:start+len(x)],axis)
        seen.append((slot,x.clone()))
        count=retain if slot==2 else 1
        return torch.tensor([[4]*(count-1)+[2]+[-1]*(capacity+1-count)]),torch.tensor([count])
    def pad(ids,cap,*a,**kw):
        return torch.cat((ids,ids.new_zeros(cap-len(ids))))
    def gather(ids,positions,*args):
        assert tokens is ids and positions is pos
        return tokens,pos
    def counted(num,seq,cu,*args):
        assert num.tolist()==[retain,1]
        return num,cu.diff()-num
    env=dict(np=np, torch=torch, rejection_sample=reject, lmhead_tp_enable=lambda:special,
             lmhead_tp_pad_rows=pad, PROCESSED_LOGPROBS_MODES=set(),
             get_max_chunk_logits=lambda width:n,gather_draft_sampled=gather,
             get_num_sampled_and_rejected=counted,SamplerOutput=NS)
    fn=next(v for v in ast.parse(data[REJ]).body if isinstance(v,ast.FunctionDef)
            and v.name=='_iter_request_chunks')
    exec('from __future__ import annotations\n'+ast.unparse(fn), env)
    class NativeSampler(V2Sampler):
        compute_nans=return_sampling_mask=use_fp64_gumbel=False
        trace_replay_state=None
        logprobs_mode='raw_logprobs'
        needs_logits_processing=may_mask_logits=Mask()
        sampling_states=NS(temperature=NS(gpu=None),seeds=NS(gpu=None),max_num_logprobs=lambda _:0)
        def get_logprobs_dims(self,*args):
            return None
    class NativeVerify:
        synthetic_conditional_rates=None
        use_block_verification=enable_adaptive_verification=False
        fly_window_size=fly_entropy_top_k=0
        fly_entropy_threshold=0.
        num_speculative_steps=capacity
        def _watermarking_kwargs(self,*args):
            return {}
        def _get_logprobs_tensors(self,sampled,count,x,*args):
            raw_logprobs.append(x.clone())
    for owner,key,cls,names in (
            (NativeSampler,SAM,'Sampler',('apply_sampling_params','sample')),
            (NativeVerify,REJ,'RejectionSampler',('_verify','_verify_in_chunks','__call__'))):
        for attr in names:
            setattr(owner,attr,method(data,key,cls,attr,env))
    runner=Run()
    runner.speculator=NS(draft_logits=cache)
    runner.num_speculative_steps=capacity
    runner.decode_query_len=capacity+1
    runner.sampler=NativeSampler()
    runner.rejection_sampler=NativeVerify()
    runner.rejection_sampler.sampler=runner.sampler
    runner.model=NS(compute_logits=lambda x:x)
    runner.model_state=NS(compute_sample_logits=lambda x:x,num_new_sampled_tokens_per_step=1)
    runner.masked_token_ids=None
    runner._lmhead_tp_max_num_logits=lambda:n+3
    runner_cls='NPUModelRunner' if special else 'GPUModelRunner'
    runner.sample=method(data,(A if special else G)+'model_runner.py',runner_cls,'sample',env).__get__(runner)
    runner.batch=NS(req_ids=['a','b'],num_reqs=2,idx_mapping_np=np.array([2,0]),idx_mapping=torch.tensor([2,0]),
                    cu_num_logits_np=cu,cu_num_logits=torch.tensor(cu),input_ids=tokens,positions=pos,
                    seq_lens=torch.tensor([4+n,3]),seq_lens_cpu_upper_bound=torch.tensor([4+n,3]),
                    num_draft_tokens=drafts,num_draft_tokens_per_req=np.array([drafts,0]),
                    logits_indices=torch.arange(n+1),expanded_idx_mapping=torch.tensor([2]*n+[0]),
                    expanded_local_pos=torch.tensor(list(range(n))+[0]))
    h=Sampling(runner,runner.tokenizer,W,[7],13,name,'high',
               spec=NS(method=spec_method,num_speculative_tokens=capacity))
    h.attach()
    try:
        register(runner)
        out,counts,rejected=runner.sample(raw,runner.batch,None)
        assert not h.reason,h.reason
        assert [z[0] for z in seen]==[2,0]
        assert torch.equal(torch.cat(raw_logprobs),before[0])
        assert all(torch.equal(a,b) for a,b in zip(before,(raw,tokens,cache),strict=True))
        scores_in=torch.cat([v for _,v in seen])
        assert torch.equal(scores_in[:,[5,7]],raw[:,[5,7]])
        delta=(scores_in!=raw).any(-1)
        assert h.counts['changed']==int(delta[:retain].sum()+delta[-1])
        assert h.counts['unreturned_changed']==int(delta[retain:n].sum())
        assert h.counts['eligible']==retain+1 and h.counts['accepted_drafts']==retain-1
        assert h.sampling_report()['verification']=='observed'
        assert counts.tolist()==[retain,1] and rejected.tolist()==[n-retain,0]
        assert out.sampled_token_ids[0,:retain].tolist()==[4]*(retain-1)+[2]
    finally:
        h.detach()
    assert not h.pending and not h.hooks and '_verify' not in vars(runner.rejection_sampler)
    return dict(effect=name,method_label=spec_method,capacity=capacity,drafts=drafts,
                runner=runner_cls,raw_logprobs_input_unchanged=True,draft_cache_unchanged=True,
                verified_chunks=len(seen),returned=retain+1,rejected=n-retain,
                changed=h.counts['changed'],unreturned_changed=h.counts['unreturned_changed'],
                native_acceptance_kernel='CPU double',detached=True)

def linear_matrix():
    images=[]
    for row in json.loads((SIDE/'muse-adapter-review/dual-images.json').read_bytes())['runs']:
        data=sources(row,Path('D:/CodexArchives/framework-images'),SIDE/'.muse-v035-ref')
        tests=[linear_check(data,mode,label,limit,count,name) for mode in (False,True)
               for label,limit,count in [('mtp',1,1),('eagle',3,2),('eagle3',8,7),('dflash',5,5)]
               for name in NAMES]
        images.append(dict(image=row['image_id'],version=row['image']['versions']['vllm-ascend'],
                           soc=row['image']['soc'],verified_source_hashes={k:row['image']['files'][k] for k in data},
                           tests=tests))
    assert len(images)==4
    return images
