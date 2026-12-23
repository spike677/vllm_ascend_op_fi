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
