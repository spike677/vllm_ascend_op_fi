import copy
from types import SimpleNamespace as N
from unittest import TestCase
from unittest.mock import patch

import torch

from fault_injection.b3.service_catalogue import CONTRACTS, SAMPLING_NAME, describe, model_contract
from fault_injection.b3.service_sampling import V41Sampling, Q4Sampling
from fault_injection.b3.service_sampling_site import CDF_SITE,validate_group

SPEC=CONTRACTS[SAMPLING_NAME]


class TP(TestCase):
    def test_contract_runtime_and_description(self):
        for cls in (Q4Sampling,V41Sampling):
            c=model_contract(SPEC,cls.model)
            entry=describe(SAMPLING_NAME,cls.model)
            self.assertEqual((entry['handler'],entry['semantic_version'],entry['gain']),
                             (c.mode,c.version,c.gain))
            self.assertEqual(entry['consumer'],c.role.reader(cls.model))
        self.assertNotEqual(describe(SAMPLING_NAME,'q4')['handler'],
                            describe(SAMPLING_NAME,'v41')['handler'])

    def test_ordered_replica_ownership(self):
        members=list(range(8))
        dispatch=dict(model='q4',mode=SPEC.mode,gain=SPEC.gain,version=SPEC.version,
                      consumer=SPEC.role.reader('q4'))
        sites=[dict(site=CDF_SITE,method='Q4Sampling',role=SPEC.role.key,
                    operands={'sampler':'test'},replica={'sampler':'test'},dispatch=dispatch.copy(),
                    ownership=dict(layout='unsharded_sampler',member=i,members=members))
               for i in members]
        validate_group(sites,members,SPEC)
        for invalid in (sites[:-1],sites[::-1],sites[:-1]+[sites[0]]):
            with self.assertRaises(ValueError):
                validate_group(invalid,members,SPEC)
        changed=copy.deepcopy(sites)
        changed[-1]['dispatch']['mode']='exponential_noise'
        with self.assertRaises(ValueError):
            validate_group(changed,members,SPEC)


class Sampler:
    def __init__(self,leaf):
        self.leaf=leaf

    def sample(self,logits,sampling_metadata):
        meta=sampling_metadata
        if not meta.all_random:
            greedy=logits.argmax(dim=-1)
            if meta.all_greedy:
                return greedy,None
        ids=self.leaf.random_sample(logits.softmax(-1),meta.generators)
        if not meta.all_random:
            ids=torch.where(meta.temperature<self.leaf._SAMPLING_EPS,greedy,ids,out=greedy)
        return ids,None


def random_sample(p,generators):
    noise=torch.empty_like(p)
    if len(generators)!=p.shape[0]:
        noise.exponential_()
    for i,g in generators.items():
        noise[i].exponential_(generator=g)
    return p.div_(noise).argmax(-1).view(-1)


class Runtime(TestCase):
    def run_case(self,t,discard=()):
        n=len(t)
        meta=N(all_greedy=not any(t),all_random=all(t),temperature=torch.tensor(t),
               generators={i:torch.Generator().manual_seed(i+42) for i in range(n) if t[i]})
        leaf=N(random_sample=random_sample,_SAMPLING_EPS=1e-5)
        sampler=Sampler(leaf)
        runner=N(sampler=sampler,num_discarded_requests=len(discard),
                 discard_request_indices=N(np=discard),
                 input_batch=N(sampling_metadata=meta,num_reqs=n,req_ids=list(map(str,range(n)))))
        with patch('fault_injection.b3.service_sampling_site.inspect_reader',
                   return_value=(sampler,leaf,random_sample,lambda:random_sample)):
            binding=V41Sampling(runner,sampler,None,SPEC,measure=True)
        logits=torch.tensor([[0.,1.,2.,1.]]*n)
        initial=torch.random.get_rng_state()
        binding.attach()
        try:
            first=sampler.sample(logits,meta)[0]
            second=sampler.sample(logits,meta)[0]
        finally:
            binding.detach()
        self.assertNotIn('sample',vars(sampler))
        self.assertIs(leaf.random_sample,random_sample)
        for i,g in meta.generators.items():
            ref=torch.Generator().manual_seed(42+i)
            for _ in range(2):
                torch.empty(4).exponential_(generator=ref)
            self.assertTrue(torch.equal(g.get_state(),ref.get_state()))
        if not any(t) or all(t):
            self.assertTrue(torch.equal(initial,torch.random.get_rng_state()))
        for i,temp in enumerate(t):
            if not temp:
                self.assertEqual((first[i].item(),second[i].item()),(2,2))
        return binding.report()

    def test_mixed_continuous_and_restore(self):
        r=self.run_case([.7,0.,.9],(2,))
        self.assertTrue(r['idle'])
        self.assertEqual(r['attempts']['hits'],2)
        self.assertEqual(r['sampling']['changed'],4)
        self.assertEqual(r['sampling']['eligible'],2)
        self.assertEqual(r['sampling']['greedy'],2)
        self.assertEqual(r['sampling']['discarded'],2)

    def test_all_random_and_greedy_noop(self):
        self.assertEqual(self.run_case([.7,.9])['attempts']['hits'],2)
        r=self.run_case([0.,0.])
        self.assertEqual(r['attempts']['hits'],0)
        self.assertEqual(r['skipped'],{'GREEDY':2})
        self.assertEqual(self.run_case([0.,.5],(1,))['attempts']['hits'],0)

class MeasureIdentity(TestCase):
    def test_only_real_read_only_wrapper_is_accepted(self):
        import tempfile
        from pathlib import Path
        from fault_injection.b3.service_logits import LogitTap
        from fault_injection.b3.service_sampling_site import _runner_sample
        class Runner:
            model=N(compute_logits=lambda x:x)
            def sample(self,hidden,batch):
                return self.model.compute_logits(hidden)
        target=Runner()
        with tempfile.TemporaryDirectory() as root:
            _runner_sample(target,Runner.sample,False)
            with patch('fault_injection.b3.service_logits.Path',return_value=Path(root)):
                tap=LogitTap(target,0)
            _runner_sample(target,Runner.sample,True)
            with self.assertRaises(ValueError):
                _runner_sample(target,Runner.sample,False)
            tap.valid=1
            with self.assertRaisesRegex(ValueError,'MEASURE_OWNER'):
                _runner_sample(target,Runner.sample,True)
            tap.valid=None
            target.sample=lambda *args:None
            with self.assertRaisesRegex(ValueError,'MEASURE_WRAPPER'):
                _runner_sample(target,Runner.sample,True)

class CdfBinding(TestCase):
    def test_only_active_call_reuses_random_positions(self):
        def op(logits,mapping,temperature,seed,pos,**kw):
            seen.append(pos.tolist())
            return pos.to(torch.int64)
        class Runner:
            def sample(self,hidden_states,input_batch):
                state=self.sampler.sampling_states
                pos=input_batch.positions[input_batch.logits_indices]
                tokens=leaf.gumbel_sample(hidden_states,input_batch.expanded_idx_mapping,
                                         state.temperature.gpu,state.seeds.gpu,pos,
                                         apply_temperature=False,is_drafting=False)
                return N(sampled_token_ids=tokens[:,None]),torch.tensor([1,1,0]),None
        runner=Runner()
        sampler=N(trace_replay_state=None,sampling_states=N(
            temperature=N(gpu=torch.tensor([0.,.9,.7])),seeds=N(gpu=torch.tensor([42,0,8]))))
        runner.sampler=sampler
        runner.batch_sharder=None
        leaf=N(gumbel_sample=op)
        seen=[]
        m=torch.tensor([1,0,2])
        batch=N(num_draft_tokens=0,num_reqs=3,req_ids=['a','b','c'],expanded_idx_mapping=m,
                idx_mapping_np=m.numpy(),positions=torch.cat([torch.arange(i) for i in (49,31,14)]),
                query_start_loc_np=[0,49,80,94],logits_indices=torch.tensor([48,79,93]),num_computed_prefill_tokens_np=[0,0,0],
                prefill_len_np=[49,31,20],num_scheduled_tokens=[49,31,14])
        x=torch.zeros(3,64)
        with patch('fault_injection.b3.service_sampling_site.inspect_reader',
                   return_value=(runner,leaf,op,lambda:op)):
            b=Q4Sampling(runner,sampler,None,SPEC,measure=True)
        runner.sample(x,batch)
        b.attach()
        try:
            runner.sample(x,batch)
            runner.sample(x,batch)
        finally:
            b.detach()
        runner.sample(x,batch)
        self.assertIs(leaf.gumbel_sample,op)
        self.assertNotIn('sample',vars(runner))
        self.assertEqual(seen,[[48,30,13],[0,30,13],[0,30,13],[48,30,13]])
        self.assertEqual(b.report()['sampling']['changed'],2)
        self.assertEqual(b.report()['sampling']['mixed'],2)
        self.assertEqual(b.report()['skipped'],{})
        self.assertTrue(b.report()['idle'])
