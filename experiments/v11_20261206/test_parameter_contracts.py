import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.parameter_contracts import ParameterContracts,definitions,review,bind
from fault_injection.b3.parameter_observer import PARAMETER_RULES
from fault_injection.b3.contract_dataflow import SchemaRule
from fault_injection.b3.quant_contract_join import QMM
from fault_injection.b3.foundation_binding import ZERO,mac

LIB=torch.library.Library('dcat_parameter_contract_test','DEF')
LIB.define(QMM.replace('npu::npu_quant_matmul','qmm'))
LIB.impl('qmm',lambda x,w,s,**kw:((x.float()@w.float())*s.float()).to(torch.bfloat16),'CPU')
OP=torch.ops.dcat_parameter_contract_test.qmm.default

class QuantMethod:
    def apply(self,layer,x,bias=None):return OP(x.to(torch.int8),layer.weight,layer.weight_scale)
class UnquantizedEmbeddingMethod:
    def apply(self,layer,x,bias=None):return torch.nn.functional.linear(x,layer.weight,bias)
class Layer(torch.nn.Module):
    def __init__(self,head=False):
        super().__init__();self.quant_method=UnquantizedEmbeddingMethod() if head else QuantMethod()
        self.weight=torch.nn.Parameter(torch.ones((16,4) if head else (4,4),dtype=torch.bfloat16 if head else torch.int8),requires_grad=False)
        if not head:
            self.weight_scale=torch.ones(4,dtype=torch.bfloat16);self.weight_scale_fp32=self.weight_scale.float()
        else:
            self.tp_rank=0;self.tp_size=1;self.org_vocab_size=self.num_embeddings=self.org_vocab_size_padded=self.num_embeddings_padded=16
            self.shard_indices=types.SimpleNamespace(padded_org_vocab_start_index=0,padded_org_vocab_end_index=16,
                padded_added_vocab_start_index=16,padded_added_vocab_end_index=16,org_vocab_start_index=0,
                org_vocab_end_index=16,added_vocab_start_index=16,added_vocab_end_index=16)
    def forward(self,x):return self.quant_method.apply(self,x)

def runtime():
    model=torch.nn.Module();model.add_module('proj',Layer());model.add_module('head',Layer(True))
    cache={name:[('head',model.head)] if name=='b3.row12.vocabulary_collapse' else [('proj',model.proj)] for name in definitions()}
    r=types.SimpleNamespace(model=model,modules=dict(model.named_modules()),target_cache=cache,
        runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['r'],req_id_to_index={'r':0})),
        rank=0,group=types.SimpleNamespace(members=(0,)),boot_id='cpu-only',owner=None,in_step=False,
        module_contracts=types.SimpleNamespace(observer=None),quant_contracts=types.SimpleNamespace(observer=None),
        permanent_bindings=[],contract_store=types.SimpleNamespace(foundation=lambda:dict(status='PASS')),
        audit=lambda:dict(owner=None,recovery_required=False,**{k:0 for k in ZERO}),fence=lambda:None,
        exchange=lambda row:[row])
    r.parameter_contracts=ParameterContracts(r);return r

class ParameterContractTests(unittest.TestCase):
    def test_actual_cpu_read_capture_and_private_probe_never_change_model(self):
        r=runtime();p=r.parameter_contracts
        schemas=tuple(rule for rule in PARAMETER_RULES if rule.schema!=QMM)+(SchemaRule(str(OP._schema),'numeric',('x2','scale')),)
        before=[tensor.detach().clone() for tensor in r.model.parameters()]
        with patch('fault_injection.b3.parameter_contracts.current'),patch('fault_injection.b3.parameter_observer.PARAMETER_RULES',schemas), \
             patch('fault_injection.b3.parameter_observer.QMM',str(OP._schema)),patch.dict('os.environ',{'DCAT_V11_HOST_ATTESTATION_KEY':'a'*64}):
            p.begin('baseline')
            with p.scope(types.SimpleNamespace(num_scheduled_tokens={'r':2})):
                result=r.model.head(r.model.proj(torch.ones(2,4,dtype=torch.bfloat16)))
            report=p.stop();proof=review(report)
            self.assertEqual(set(proof['parameters']),{'proj:weight','proj:weight_scale','head:weight'})
            statement=dict(schema='dcat.parameter-private-probe.v1',nonce='cpu-nonce',members=[0],
                workers={'0':r.boot_id},ingress_drained=True,own_scheduler_paused=True)
            payload=dict(statement=statement,mac=mac(statement));probe=p.probe(payload)
            self.assertFalse(probe['live_parameter_mutation_recovery_tested'])
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,r.model.parameters())))
            self.assertEqual(probe['vocabulary']['by_rank']['0']['local_rows'],[10,11,12])
            with self.assertRaisesRegex(ValueError,'ALL_RANK_REFUSED'):p.probe(payload)
            for tensor in r.model.parameters():self.assertEqual(tensor._version,0)
            self.assertEqual(result.shape,(2,16))

    def test_no_capture_or_foreign_statement_cannot_probe_and_missing_rank_cannot_bind(self):
        r=runtime()
        with self.assertRaisesRegex(ValueError,'ALL_RANK_REFUSED'):r.parameter_contracts.probe({'PASS':True})
        r.group.members=(0,1)
        with self.assertRaisesRegex(ValueError,'ALL_RANK_BIND_REFUSED'):bind(r)

if __name__=='__main__':unittest.main()
