import copy
import inspect
import types
import unittest
from unittest.mock import patch

import torch
from fault_injection.b3 import quant_contract_join as joins
from fault_injection.b3 import quant_contract_observer as capture
from fault_injection.b3 import quant_contracts as contracts
from fault_injection.b3.environment import fingerprint
from test_quant_contract_join import sample, tensor


LIB = torch.library.Library('dcat_contract_quant_cpu', 'DEF')
LIB.define(joins.DQ.replace('npu::npu_dynamic_quant', 'dq'))
LIB.define(joins.QMM.replace('npu::npu_quant_matmul', 'qmm'))
LIB.impl('dq', lambda x, **kw: (x.round().clamp(-128,127).to(torch.int8),
                              torch.ones(x.shape[0],dtype=torch.float32)), 'CPU')
LIB.impl('qmm', lambda x,w,s,**kw: (x.float()@w.float()).to(torch.bfloat16), 'CPU')
DQ = torch.ops.dcat_contract_quant_cpu.dq.default
QMM = torch.ops.dcat_contract_quant_cpu.qmm.default


class Scheme:
    def apply(self,layer,x,bias=None,tp_rank=0):
        q,s=DQ(x,dst_type=1)
        return QMM(q,layer.weight,layer.weight_scale,pertoken_scale=s,output_dtype=15,bias=bias)


class QuantPipelineTests(unittest.TestCase):
    def test_real_apply_dispatch_pair_and_numeric_consumer(self):
        layer=types.SimpleNamespace(weight=torch.ones(4,3,dtype=torch.int8),weight_scale=torch.ones(3,dtype=torch.bfloat16))
        runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['r'],req_id_to_index={'r':0}))
        o=capture.QuantObserver(torch.nn.Identity(),runner,rank=0);scheme=Scheme()
        original=scheme.apply;x=torch.arange(8,dtype=torch.bfloat16).reshape(2,4)
        contracts.QuantContracts._observe_apply(o,'layer.proj',layer,scheme,original,inspect.signature(Scheme.apply))
        with patch.object(joins,'DQ',str(DQ._schema)),patch.object(joins,'QMM',str(QMM._schema)), \
             patch.object(capture,'OBSERVED_SCHEMAS',(str(DQ._schema),str(QMM._schema))):
            with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'r':2}),),{}):
                y=scheme.apply(layer,x)
                result=y@torch.ones(3,2,dtype=torch.bfloat16)
            o.remove()
            self.assertEqual(o.errors,[])
            value=joins.review_float_pages([o.page(0,256)],['layer.proj'])
            self.assertEqual(len(value['pairs']),1)
            self.assertEqual(value['pairs'][0]['read']['consumers'][0]['consumer']['schema'],str(torch.ops.aten.mm.default._schema))
            self.assertTrue(torch.equal(result,torch.tensor([[18,18],[66,66]],dtype=torch.bfloat16)))
            pages=copy.deepcopy([o.page(0,256)])
            qmm=next(e for e in pages[0]['events'] if e.get('schema')==str(QMM._schema))
            qmm['inputs']['pertoken_scale'][0]['storage_id']='foreign-scale'
            pages[0]['sha256']=fingerprint({k:v for k,v in pages[0].items() if k!='sha256'})
            with self.assertRaisesRegex(ValueError,'SCALE_JOIN'):
                joins.review_float_pages(pages,['layer.proj'])
        self.assertIs(scheme.apply.__func__,original.__func__)

    def test_replacement_shape_alone_never_admits_baseline(self):
        start,end,events=sample()
        events[1]['inputs']['x1']=[tensor('private-q',[3,8],'torch.int8')]
        with self.assertRaisesRegex(ValueError,'QUANTIZED_JOIN'):
            joins.join_float_apply(start,end,events,scheduled_tokens=3)
        value=joins.join_float_apply(start,end,events,scheduled_tokens=3,handler='saturation')
        self.assertTrue(value['runtime_pair_guard_required'])
        self.assertFalse(value['qualification_granted'])

    def test_fault_capture_without_positive_guard_counters_is_rejected(self):
        name='b3.row9.quant_saturation';definition=contracts.definitions()[name]
        report=dict(phase='fault',recipe_name=name,roles={definition['roles'][0]:['layer.proj']},
                    active_sites=['layer.proj'],complete=True,errors=[],handler='saturation',
                    counter_delta={'layer.proj':[0,0,0]})
        report['sha256']=fingerprint(report)
        with self.assertRaisesRegex(ValueError,'PAIR_GUARD_OR_CONSUMPTION_FAILED'):contracts.review(report)

    def test_missing_rank_refuses_without_committing_any_binding(self):
        runtime=types.SimpleNamespace(quant_contracts=types.SimpleNamespace(role_sites={},sources={},last_report=None),
            contract_store=types.SimpleNamespace(),owner='foreign',in_step=False,
            group=types.SimpleNamespace(members=(0,1)),rank=0,
            exchange=lambda row:[row])
        runtime.quant_contracts.observer=None
        with self.assertRaisesRegex(ValueError,'ALL_RANK_BINDING_REFUSED'):contracts.bind(runtime)

    def test_actual_n_rank_group_identity_never_infers_members(self):
        for members in ((3,), (2,4), (1,3,5,7), tuple(range(8))):
            r=types.SimpleNamespace(group=types.SimpleNamespace(members=members,local_rank=len(members)-1),
                comm_group=types.SimpleNamespace(ranks=list(members),rank_in_group=len(members)-1,unique_name='tp:actual'))
            self.assertEqual(contracts.group_identity(r)['members'],list(members))
            r.comm_group.ranks=list(members)+[99]
            with self.assertRaisesRegex(ValueError,'ACTUAL_TP_GROUP_REQUIRED'):contracts.group_identity(r)


if __name__=='__main__':unittest.main()
