"""MRv2 verification contracts with CPU tensors, no drafter or rejection kernels."""
from types import SimpleNamespace as NS
import unittest

import torch

import test_effect_client as rpc
from test_effect_linear import Linear, activate
from test_effect_sampling import W, scores
from dcatpfi_tools.effect_worker import _create

# Examples from distinct proposal strategies, never a product allowlist.
DRAFTERS=('mtp','multi_module_mtp','gemma4','eagle','eagle3','dflash','dflash2',
          'dspark','standalone_ar','ngram','suffix','future_linear')


def mode(r, name):
    r.ascend_config=NS(rejection_sampler_config=NS(enable_entropy_verify=False))
    r.spec.rejection_sample_method=name
    r.rejection_sampler.use_block_verification=name=='block'
    if name=='synthetic':
        r.rejection_sampler.synthetic_conditional_rates=torch.linspace(1.,0.,r.num_speculative_steps)
    return r


class Contracts(unittest.TestCase):
    def test_drafter_independent_verified_paths(self):
        for method in DRAFTERS:
            for variant in ('standard','block','synthetic'):
                with self.subTest(drafter=method,variant=variant):
                    r=mode(Linear(method,3,actual=2,accepted=1),variant)
                    if method in ('ngram','suffix'):
                        r.speculator.draft_logits=None
                    h=activate(r)
                    try:
                        before=r.raw_drafts.clone()
                        r.sample(scores(4),r.batch)
                        self.assertIsNone(h.reason)
                        self.assertTrue(torch.equal(r.raw_drafts,before))
                        self.assertEqual(h.counts['accepted_drafts'],1)
                        self.assertEqual(h.sampling_report()['verification_mode'],variant)
                        self.assertEqual(h.sampling_report()['verification'],'observed')
                    finally:
                        h.detach()
                    self.assertFalse(h.hooks)
                    self.assertNotIn('_verify',vars(r.rejection_sampler))

    def test_conflicting_or_unsupported_modes_cannot_install(self):
        for variant,field,value in [
                ('standard','use_block_verification',True),('block','use_block_verification',False),
                ('block','synthetic_conditional_rates',torch.ones(3)),('block','watermark_key',0),
                ('block','use_fp64',True),('block','use_entropy_verify',True),
                ('block','fly_window_size',1),('fly','fly_window_size',3),
                ('synthetic','fly_window_size',1),('synthetic','use_block_verification',True),
                ('synthetic','synthetic_conditional_rates',None),
                ('standard','synthetic_conditional_rates',torch.ones(3))]:
            r=mode(Linear('mtp',3),variant)
            setattr(r.rejection_sampler,field,value)
            with self.assertRaisesRegex(ValueError,'DECODING_MODE'):
                activate(r)
            self.assertNotIn('sample',vars(r))
        for bad in ('ascend_entropy','fp64','mapped','adaptive','watermark'):
            r=mode(Linear('dflash2',3,local=[2]),'block')
            if bad=='ascend_entropy':
                r.ascend_config.rejection_sampler_config.enable_entropy_verify=True
            elif bad=='fp64':
                r.sampler.use_fp64_gumbel=True
            elif bad=='adaptive':
                r.spec.enable_adaptive_verification=True
            elif bad=='watermark':
                r.sampler.watermark_key=1
            else:
                cache=NS(row_mapping=torch.tensor([-1,-1,0]),inverse_row_mapping=torch.tensor([2]),
                         owners_of=lambda slots:([1,0],None),values=r.raw_drafts)
                r.batch_sharder.tp_rank,r.batch_sharder.tp_size=1,2
                r.batch_sharder.draft_logits=r.speculator.draft_logits=cache
            with self.assertRaisesRegex(ValueError,'DECODING_MODE|DRAFT_CACHE_LAYOUT'):
                activate(r)
            self.assertNotIn('_verify',vars(r.rejection_sampler))

    def test_invalid_rates(self):
        for rates in ([1.,.5,0.],torch.ones(2),torch.ones((3,1)),torch.ones(3,dtype=torch.float64),
                      torch.ones(3,dtype=torch.int32),torch.ones(6)[::2],
                      *(torch.tensor([1.,.5,v]) for v in (-.01,1.01,float('nan'),float('inf')))):
            r=mode(Linear('eagle',3),'synthetic')
            r.rejection_sampler.synthetic_conditional_rates=rates
            with self.assertRaisesRegex(ValueError,'SYNTHETIC_RATES'):
                activate(r)
            self.assertNotIn('apply_sampling_params',vars(r.sampler))

    def test_speculative_nan_local_opt_in_only(self):
        from test_effect_sampling import register
        from unittest.mock import patch
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        w=rpc.Native().workers[0]
        r=w.model_runner=mode(Linear('mtp',3,actual=2,accepted=1),'standard')
        w.vllm_config.speculative_config=r.spec
        with TemporaryDirectory() as tmp, patch.object(Path, 'home', return_value=Path(tmp)):
            p=Path(tmp)/'.config/dcat/accuracy_injection_effects.json'
            p.parent.mkdir(parents=True)
            for flag,model in [(False,'model'),('true','model'),(True,'other'),(True,'model')]:
                p.write_text(json.dumps(dict(default=dict(model=model,port=1234),
                                             allow_speculative_nan=flag)))
                if flag is not True or model!='model':
                    with self.assertRaises(ValueError):
                        _create(w,'effect.nan','high',{},'generation')
                    continue
                hook=_create(w,'effect.nan','high',{},'generation')
                hook.attach()
                try:
                    register(r)
                    before=r.raw_drafts.clone()
                    r.sample(scores(4),r.batch)
                    self.assertIsNone(hook.reason)
                    self.assertTrue(torch.equal(r.raw_drafts,before))
                    self.assertGreater(hook.counts['changed_scores'],0)
                    self.assertEqual(hook.observation()['native'],'unobserved')
                finally:
                    hook.detach()
                self.assertFalse(hook.hooks)

    def test_nan_default_refuses_speculative_kernel(self):
        w=rpc.Native().workers[0]
        for method in DRAFTERS:
            r=w.model_runner=mode(Linear(method,3),'standard')
            w.vllm_config.speculative_config=r.spec
            with self.assertRaisesRegex(ValueError,'EFFECT_DECODING_MODE'):
                _create(w,'effect.nan','high',{},'generation')
            self.assertNotIn('sample',vars(r))
            self.assertFalse(r.calls)


class Local:
    adaptive_verification_enabled=True
    def __init__(self,slots,actual):
        self.slots=slots
        self.actual=actual
        self.skew=False

    def shard_sampler_inputs(self,batch,grammar):
        edges=[0]
        for slot in self.slots:
            edges.append(edges[-1]+self.actual[slot])
        names=dict(zip(batch.idx_mapping_np,batch.req_ids))
        local=NS(req_ids=[names[k] for k in self.slots],idx_mapping_np=self.slots,
                 num_draft_tokens=edges[-1]-len(self.slots),num_draft_tokens_per_req=[3]*len(self.slots),
                 cu_num_logits_np=edges,cu_num_logits=torch.tensor(edges))
        if self.skew:
            local.cu_num_logits[-1]-=1
        return local,None,None,None


class Adaptive(Linear):
    def __init__(self, widths=(2,3), local=None):
        super().__init__('dspark',3)
        mode(self,'standard')
        self.spec.enable_adaptive_verification=True
        self.rejection_sampler.enable_adaptive_verification=True
        self.adaptive_verification=object()
        self.actual=dict(zip(self.batch.idx_mapping_np,widths))
        self.batch.num_draft_tokens_per_req=[3,3]
        self.batch.num_draft_tokens=sum(widths)-2
        self.batch.cu_num_logits_np=[0,4,8]
        self.batch.cu_num_logits=torch.tensor([0,widths[0],sum(widths)],dtype=torch.int32)
        self.batch_sharder=Local(local,self.actual) if local is not None else None
        self.skew_verify=self.skew_return=self.bypass=False

    def sample(self, hidden_states, input_batch, grammar_output=None):
        b=input_batch
        if self.batch_sharder is not None:
            b=self.batch_sharder.shard_sampler_inputs(b,grammar_output)[0]
        slots=b.idx_mapping_np
        if slots:
            idx=torch.tensor(slots)
            edges=[0]
            for k in slots:
                edges.append(edges[-1]+self.actual[k])
            expanded=torch.tensor([k for k in slots for _ in range(self.actual[k])])
            local=torch.tensor([i for k in slots for i in range(self.actual[k])])
            pos=self.sampler.req_states.total_len.gpu[expanded]-1+local
            draft=torch.where(local>0,4,3)
            logits=hidden_states[:edges[-1]]
            if edges[-1]>len(slots) and not self.bypass:
                if self.skew_verify:
                    edges[-1]+=1
                self.rejection_sampler._verify(logits,self.speculator.draft_logits,draft,
                    pos,torch.tensor(edges),idx,slots,expanded,local,None)
            else:
                self.sampler.sample(logits,expanded,idx,slots,pos,draft,local,None)
        widths=list(self.actual.values())
        count=[min(2,w) for w in widths]
        rejects=[w-c for w,c in zip(widths,count)]
        if self.skew_return:
            rejects[0]+=1
        words=[[4]*(c-1)+[2]+[-1]*(4-c) for c in count]
        return NS(sampled_token_ids=torch.tensor(words)),torch.tensor(count),torch.tensor(rejects)

class Admission(unittest.TestCase):
    def test_compressed_global_and_tp_local_widths(self):
        for local in (None,[2,0],[0,2],[0],[2],[]):
            r=Adaptive(local=local)
            h=activate(r)
            try:
                r.sample(scores(5),r.batch)
                n=2 if local is None else len(local)
                self.assertIsNone(h.reason)
                self.assertTrue(h.sampling_report()['adaptive_verification'])
                self.assertEqual(h.counts['accepted_drafts'],n)
                self.assertEqual(h.counts['eligible'],2*n)
                self.assertEqual(h.counts['rejected_suffix'],int(local is None or 0 in local))
                self.assertEqual(h.counts['empty_shard'],int(not n))
            finally:
                h.detach()

    def test_zero_admission_and_mixed_local_ordinary(self):
        for widths,local in [((1,1),None),((1,1),[0,2]),((1,3),[2]),((1,3),None)]:
            r=Adaptive(widths,local)
            h=activate(r)
            try:
                for _ in range(2):
                    r.sample(scores(sum(widths)),r.batch)
                    self.assertIsNone(h.reason)
                    if widths==(1,1):
                        r.batch.cu_num_logits_np=[0,1,2]
                self.assertEqual(h.counts['ordinary_requests'],2*widths.count(1))
                self.assertEqual(h.counts['verify_requests'],2 if local is None and widths[1]>1 else 0)
            finally:
                h.detach()

    def test_bad_device_schedule_verifier_and_native_readback(self):
        for bad in ('missing','oversize','negative','zero','float','wrong_total','header',
                    'schedule','shard','verify','bypass','return'):
            r=Adaptive(local=[2,0] if bad=='shard' else None)
            if bad=='missing':
                del r.batch.cu_num_logits
            elif bad=='header':
                r.batch.num_draft_tokens=4
            elif bad=='schedule':
                r.batch.num_draft_tokens_per_req=[1,3]
            elif bad=='shard':
                r.batch_sharder.skew=True
            elif bad=='verify':
                r.skew_verify=True
            elif bad=='return':
                r.skew_return=True
            elif bad=='bypass':
                r.bypass=True
            else:
                r.batch.cu_num_logits=torch.tensor(dict(oversize=[0,5,6],negative=[0,-1,5],
                    zero=[0,0,5],float=[0.,2.,5.],wrong_total=[0,2,4])[bad])
            h=activate(r)
            try:
                r.sample(scores(5),r.batch)
                self.assertTrue(h.reason and h.reason.startswith('EFFECT_'),bad)
                self.assertFalse(h.counts['eligible'])
                if bad!='return':
                    self.assertIsNone(h.algorithm.mask,bad)
            finally:
                h.detach()
