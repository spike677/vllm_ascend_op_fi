from types import SimpleNamespace as Obj
import unittest
import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_worker import Binding, SqueezeV2, SqueezeV1
from fault_injection.b3.service_projection import PROJECTIONS, transform_projection, Projection
from test_squeeze_v1_19 import Runner as V1
from test_squeeze_v2_19 import Runner as V2


class Project(unittest.TestCase):
    def test_operand_boundaries(self):
        x = torch.tensor([[2., 3.], [4., 5.], [6., 7.], [8., 9.], [10., 11.]])
        q = x.to(torch.int8)
        s = torch.ones(5)
        spans = [Span('A',0,2),Span('B',2,3),Span('C',3,4)]
        a, b, reason = transform_projection(x,q,s,spans,Projection('previous'))
        self.assertIsNone(reason)
        self.assertTrue(torch.equal(a[1],q[0]) and torch.equal(a[2:],q[2:]))
        self.assertIs(b,s)
        for spec in PROJECTIONS.values():
            new, scale, _ = transform_projection(x,q,s,spans,spec)
            self.assertTrue(torch.equal(new[4],q[4]) and scale[4]==s[4])
        x[2,0] = -2.2
        q[2,0] = -2
        after, same, _ = transform_projection(x,q,s,spans,Projection('floor_fixed'))
        self.assertEqual(after[2,0],-3)
        self.assertIs(same,s)

    def test_all_consumer_paths(self):
        for runner, adapter in ((V2,SqueezeV2),(V1,SqueezeV1)):
            for name, spec in PROJECTIONS.items():
                with self.subTest(runtime=runner.__module__, name=name):
                    qsa = adapter is SqueezeV2 and spec.mode == 'previous'
                    if qsa:
                        from test_qsa_input21 import Model, row, patch
                        r = Model()
                        def inspect_readers(*unused):
                            return row.Readers(r.layer,r.proj,r.side,r.api,r.api.use_qsa_hotpath,
                                               r.hot,True,next(iter(row.PATHS)))
                    else:
                        r = runner()
                    target = r.proj if adapter is SqueezeV2 else r.layer
                    active = Binding(r,target,adapter,r.ops,measure=True)
                    batch = Obj(num_scheduled_tokens={'a':2,'b':2}, total_num_scheduled_tokens=4,
                                scheduled_spec_decode_tokens={})
                    stamp = dict(service='cpu',generation=1,owner='test',action='enable')
                    active.step('drained',stamp,name)
                    if qsa:
                        with patch.object(row,'inspect_readers',inspect_readers), patch.object(row,'_stream',return_value=7):
                            active.step('applied',stamp,name)
                            for _ in range(3):
                                r.execute_model(r.inputs)
                        self.assertEqual(active.snapshot()['readers_verified']['index_after_restore'],3)
                    else:
                        active.step('applied',stamp,name)
                        for _ in range(3):
                            r.execute_model(batch)
                    item = active.snapshot()
                    self.assertFalse(item['first_failure'], item)
                    self.assertTrue(any(x['detail']['metrics'] for x in item['examples'].values()))
                    self.assertEqual(item['attempts']['consumed'],3)
                    self.assertEqual(item['persistent_writes'],int(spec.mode in ('weight','weight_scale')))
                    stamp['action'] = 'disable'
                    closed = active.step('applied',stamp,name)
                    self.assertTrue(closed['idle_audit'])
                    self.assertEqual(r.calls,6 if qsa else 3)

    def test_failed_attach_restores_parameters(self):
        r = V2()
        active = Binding(r,r.proj,SqueezeV2,r.ops)
        r.ops.npu_quant_matmul = None
        data = dict(service='cpu',generation=1,owner='test',action='enable')
        name = 'b3.row21.weight_scale_corruption'
        with self.assertRaisesRegex(ValueError,'D032_BUSY'):
            active.step('applied',data,name)
        closed = active.step('rolled_back',data,name)
        self.assertTrue(closed['bytes_verified'])
