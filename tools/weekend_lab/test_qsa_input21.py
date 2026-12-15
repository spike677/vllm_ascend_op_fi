"""Independent packet, dispatch and restoration checks for row 20."""
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3 import service_qsa_input as row
from fault_injection.b3.service_projection import Projection
from test_squeeze_v2_19 import Runner


class Prepared:
    def __init__(self, x, s):
        self.quantized, self.scale = x, s


class Method:
    def __init__(self, r):
        self.r = r

    def apply(self, module, packet):
        if isinstance(packet, Prepared):
            q, s = packet.quantized, packet.scale
        else:
            q, s = self.r.ops.npu_dynamic_quant(packet)
        return self.r.ops.npu_quant_matmul(q, module.weight, module.weight_scale, pertoken_scale=s)


class Layer:
    fuse_indexer_projection = False
    def __init__(self, r):
        self.r = r
        self.qkv_proj = r.proj
        self.indexer = Obj(index_qk_proj=r.side)

    def forward(self, source):
        r = self.r
        if r.shared:
            q, s = r.ops.npu_dynamic_quant(source)
            r.saved = q.clone()
            packet = Prepared(q.clone() if r.mismatch else q, s)
            r.actual = packet.quantized
        else:
            packet = source
        r.proj.quant_method.apply(r.proj, packet)
        if r.shared:
            packet = Prepared(packet.quantized[:-1],packet.scale[:-1])
        for _ in range(r.index_calls):
            r.side.quant_method.apply(r.side,packet)


class Model(Runner):
    def __init__(self):
        super().__init__()
        self.shared = True
        self.index_calls = 1
        self.mismatch = False
        self.answers = []
        self.side = Obj(weight=self.proj.weight.clone(), weight_scale=self.proj.weight_scale.clone())
        self.side.quant_method = Method(self)
        self.proj.quant_method = Method(self)
        self.layer = Layer(self)
        self.hot = False
        self.api = Obj(use_qsa_hotpath=lambda:self.hot, PreparedLinearInput=Prepared,
                       can_reuse_qsa_dynamic_quant=lambda main,index:True)
        self.source = torch.tensor([[1.,2.,4.,100.],[7.,5.,3.,100.],
                                    [3.,10.,7.,100.],[5.,9.,7.,100.],[7.,5.,3.,100.],
                                    [2.,1.,2.,100.]])
        self.inputs = Obj(num_scheduled_tokens={'a':2,'b':3})

    def execute_model(self, scheduler):
        self.prepare_inputs(scheduler)
        return self.layer.forward(self.source)

    def qmm(self, x1, x2, scale, *, pertoken_scale):
        self.calls += 1
        self.answers.append(x1.clone())
        if self.fail and len(self.answers)==self.fail:
            raise RuntimeError('CONSUMER_FAILED')
        return x1.float()


class Cases(unittest.TestCase):
    def setUp(self):
        self.r = Model()
        self.stream = patch.object(row,'_stream',return_value=17)
        self.mock = self.stream.start()
        self.addCleanup(self.stream.stop)

    def configure(self, branch='direct_apply'):
        r = self.r
        key, = (k for k,v in row.PATHS.items() if v==branch)
        p = row.Readers(r.layer,r.proj,r.side,r.api,r.api.use_qsa_hotpath,r.hot,True,key)
        with patch.object(row,'inspect_readers',return_value=p):
            self.h = row.QsaInputSwap(r,r.proj,r.ops,Projection('previous'))
        self.h.attach()
        self.addCleanup(self.h.detach)

    def execute(self):
        self.r.execute_model(self.r.inputs)

    def verify(self):
        q,_ = self.r.dq(self.r.source)
        expected = q.clone()
        expected[1],expected[4] = q[0],q[3]
        self.assertTrue(torch.equal(expected, self.r.answers[0]))
        self.assertTrue(torch.equal(q[:len(self.r.answers[1])], self.r.answers[1]))
        self.assertIsNone(self.h.first_failure)
        self.assertEqual(2,self.h.events['restored_rows'])

    def test_independent(self):
        self.r.shared=False
        self.configure()
        self.execute()
        self.verify()
        self.assertEqual(1,self.h.events['index_independent'])

    def test_missing_layer_hotpath_with_module_gate(self):
        self.assertFalse(hasattr(self.r.layer,'use_qsa_hotpath'))
        self.configure()
        self.execute()
        self.verify()
        self.assertTrue(torch.equal(self.r.actual,self.r.saved))
        self.assertEqual(1,self.h.events['index_after_restore'])

    def test_hot_separate_validated(self):
        self.r.hot = True
        self.configure('module_call')
        self.execute()
        self.verify()
        self.assertTrue(self.h.report()['dispatch']['hot'])

    def test_missing_function_or_changed_hardware(self):
        self.configure()
        self.r.api.use_qsa_hotpath=None
        self.execute()
        self.assertIn('DISPATCH_CHANGED',self.h.first_failure)
        self.assertTrue(torch.equal(self.r.answers[0],self.r.saved))

    def test_fusion_missing_or_unknown(self):
        for value in (True,None,0):
            self.r.layer.fuse_indexer_projection=value
            with self.assertRaises(ValueError):
                row._separate(self.r.layer,self.r.proj)

    def test_shared_weight(self):
        self.r.side.weight=self.r.proj.weight
        with self.assertRaisesRegex(ValueError,'ALIAS'):
            row._separate(self.r.layer,self.r.proj)

    def test_different_stream(self):
        self.configure()
        self.mock.side_effect=[17,18,17,17,17,17,17]
        self.execute()
        self.assertIn('STREAM_CHANGED',self.h.first_failure)
        self.assertTrue(torch.equal(self.r.answers[0],self.r.saved))

    def test_alias_mismatch(self):
        self.configure()
        self.r.mismatch=True
        self.execute()
        self.assertIn('PACKET_ALIAS',self.h.first_failure)
        self.assertTrue(torch.equal(self.r.answers[0],self.r.saved))

    def test_missing_reader(self):
        self.r.index_calls=0
        self.configure()
        self.execute()
        self.assertIn('READER_MISSING',self.h.first_failure)
        self.assertTrue(torch.equal(self.r.saved,self.r.actual))

    def test_duplicate_reader(self):
        self.r.index_calls=2
        self.configure()
        self.execute()
        self.assertIn('INDEX_ORDER',self.h.first_failure)
        self.assertEqual(3,len(self.r.answers))
        self.assertTrue(torch.equal(self.r.saved,self.r.actual))

    def test_no_replay_main(self):
        self.r.fail=1
        self.configure()
        with self.assertRaisesRegex(RuntimeError,'CONSUMER_FAILED'):
            self.execute()
        self.assertTrue(torch.equal(self.r.saved,self.r.actual))
        self.assertEqual(1,len(self.r.answers))

    def test_no_replay_index(self):
        self.r.fail=2
        self.configure()
        with self.assertRaisesRegex(RuntimeError,'CONSUMER_FAILED'):
            self.execute()
        self.assertTrue(torch.equal(self.r.saved,self.r.actual))
        self.assertEqual(2,len(self.r.answers))
