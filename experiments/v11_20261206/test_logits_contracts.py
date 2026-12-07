import types
import unittest
from unittest.mock import patch
import torch
from test_logits_contract_observer import Model,Runner,GATHER_OP
from fault_injection.b3.logits_contract_observer import GATHER,SCHEMAS
from fault_injection.b3.logits_contracts import LogitsContracts,definitions,review,bind
from fault_injection.b3.foundation_binding import ZERO

class Sampler(torch.nn.Module):
    def forward(self,logits):return logits.argmax(-1)
class RealRunner(Runner):
    def __init__(self):super().__init__();self.sampler=Sampler()
    def execute_model(self,scheduler):pass
    def sample_tokens(self):pass
class GroupObject:
    unique_name='cpu-tp-group'
    def all_gather(self,tensor):return GATHER_OP(tensor,1,2,self.unique_name)


def runtime():
    m=Model();h=m.head
    h.tp_rank=0;h.tp_size=2;h.org_vocab_size=h.num_embeddings=h.org_vocab_size_padded=h.num_embeddings_padded=16
    h.shard_indices=types.SimpleNamespace(padded_org_vocab_start_index=0,padded_org_vocab_end_index=8,
        padded_added_vocab_start_index=16,padded_added_vocab_end_index=16,org_vocab_start_index=0,org_vocab_end_index=8,
        added_vocab_start_index=16,added_vocab_end_index=16)
    r=types.SimpleNamespace(model=m,runner=RealRunner(),rank=0,owner=None,in_step=False,boot_id='cpu-test-only',
        group=types.SimpleNamespace(members=(0,1),local_rank=0),modules=dict(m.named_modules()),
        permanent_bindings=[],module_contracts=types.SimpleNamespace(observer=None),quant_contracts=types.SimpleNamespace(observer=None),
        parameter_contracts=types.SimpleNamespace(observer=None),audit=lambda:dict(owner=None,recovery_required=False,**{k:0 for k in ZERO}))
    r.target_cache={n:[('head',h)] if 'C08' in d['required_contract_ids'] else [('model.compute_logits',m)] for n,d in definitions().items()}
    r.logits_contracts=LogitsContracts(r);return r


class LogitsContractsTests(unittest.TestCase):
    def setUp(self):
        self.group=GroupObject()
        patches=[patch('fault_injection.b3.logits_contract_observer.SCHEMAS',tuple(s for s in SCHEMAS if s!=GATHER)+(str(GATHER_OP._schema),)),
            patch('fault_injection.b3.logits_contract_join.GATHER',str(GATHER_OP._schema)),
            patch('fault_injection.b3.logits_contracts.current'),
            patch('fault_injection.b3.logits_contracts.actual_group',lambda r:(self.group,dict(members=[0,1],unique_name=self.group.unique_name)))]
        for p in patches:p.start();self.addCleanup(p.stop)
    def perform(self,r,*,nonfinite=False):
        p=r.logits_contracts;p.begin('fault' if nonfinite else 'baseline')
        self.assertNotIn('compute_logits',vars(r.model))
        with p.scope(types.SimpleNamespace(num_scheduled_tokens={'r':4})):
            out=r.model.compute_logits(torch.ones(1,4))
            if nonfinite:out=out.clone();out[0,0]=float('nan')
            p.capture_logits(out)
        with p.sample_scope((),{}):r.runner._sample(out)
        report=p.stop();p.check_current(bound=False);return review(report)
    def test_production_capture_callback_and_identity_invalidation(self):
        r=runtime();proof=self.perform(r);self.assertEqual(len(proof['heads']),1)
        self.assertEqual(len(proof['samples']),1);r.model.head.org_vocab_size=15
        with self.assertRaisesRegex(ValueError,'VOCABULARY_CHANGED'):r.logits_contracts.check_current(bound=False)
    def test_nonfinite_sample_input_still_needs_real_argmax(self):
        r=runtime();r.owner='owner';r.recipe=dict(name='generic.logits.nan',kind='logits')
        r.indices={'model.compute_logits':0};r.counts=torch.tensor([[1,1,0]])
        proof=self.perform(r,nonfinite=True);self.assertEqual(proof['heads'],[]);self.assertEqual(len(proof['samples']),1)
        r.logits_contracts.last_report['counts']['model.compute_logits']=[1,0,1]
        from fault_injection.b3.environment import fingerprint
        report=r.logits_contracts.last_report;report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'})
        with self.assertRaisesRegex(ValueError,'CONSUMPTION_COUNTS'):review(report)
    def test_missing_rank_never_binds(self):
        r=runtime();r.contract_store=types.SimpleNamespace();r.exchange=lambda row:[row]
        with self.assertRaisesRegex(ValueError,'ALL_RANK_BINDING_REFUSED'):bind(r)

if __name__=='__main__':unittest.main()
