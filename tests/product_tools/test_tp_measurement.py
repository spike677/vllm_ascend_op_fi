"""CPU tests of the observation boundary. A failed recorder must never replay SUM."""
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from dcatpfi_tools import service_tp_measurement as probe
from fault_injection.b3.service_tp_receipt import SumReceipt
from tools.service_validation.build_dedicated import stage


def host_group():
    group=Mock()
    backend=group._get_backend.return_value
    backend.get_hccl_comm_name.return_value='tp-test'
    backend.get_coll_stream_id.return_value=73
    return group,backend


def witness():
    obj=SumReceipt(lambda t:t)
    ident=dict(rank=1, tp=[0,1], boot='b'*32)
    obj.probe=probe.FirstSum(Path('unused'),ident,1,'a'*64)
    return obj


class Profile(unittest.TestCase):
    def test_first_only(self):
        group,backend=host_group()
        tensor=torch.arange(32).bfloat16()
        obj=witness()
        calls=Mock(return_value=tensor)
        with patch.object(probe,'recorder') as factory, patch.object(torch,'npu',create=True) as npu:
            for _ in range(4):
                result,_=obj.invoke(calls,tensor,group)
                self.assertIs(result,tensor)
        self.assertEqual(calls.call_count,4)
        factory.return_value.start.assert_called_once()
        factory.return_value.stop.assert_called_once()
        npu.synchronize.assert_called_once_with(tensor.device)
        for args in backend.get_hccl_comm_name.call_args_list:
            self.assertEqual(args.args,(1,))
            self.assertEqual(args.kwargs,dict(init_comm=False))
        r=obj.probe.record
        self.assertTrue(r['stopped'] and r['returned'])
        self.assertEqual(r['before'],r['after'])
        self.assertFalse(r['actual_symbol_proven'])
        self.assertEqual(r['ptr'],tensor.data_ptr())
        self.assertIsNone(r['error'])
        self.assertIsNone(obj.probe.profiler)

    def test_observer_errors(self):
        for where in ('group','start','sync','stop','after'):
            with self.subTest(where=where):
                obj=witness()
                group,backend=host_group()
                tensor=torch.tensor([5.],dtype=torch.bfloat16)
                with patch.object(probe,'recorder') as factory, patch.object(torch,'npu',create=True) as npu:
                    fail=ValueError(where)
                    if where=='group':backend.get_hccl_comm_name.side_effect=fail
                    if where=='start':factory.return_value.start.side_effect=fail
                    if where=='stop':factory.return_value.stop.side_effect=fail
                    if where=='sync':npu.synchronize.side_effect=fail
                    if where=='after':backend.get_coll_stream_id.side_effect=[73,74]
                    fn=Mock(return_value=tensor)
                    for _ in range(2):
                        got,_=obj.invoke(fn,tensor,group)
                        self.assertIs(got,tensor)
                self.assertEqual(fn.call_count,2)
                self.assertIsNotNone(obj.probe.record['error'])
                self.assertEqual(obj.probe.profiler is not None,where=='stop')
                self.assertIsNone(obj.active)

    def test_transport_error_propagates_once(self):
        obj=witness()
        group,_=host_group()
        fn=Mock(side_effect=TimeoutError('unknown'))
        with patch.object(probe,'recorder') as factory:
            with self.assertRaisesRegex(TimeoutError,'unknown'):
                obj.invoke(fn,torch.ones(4),group)
        fn.assert_called_once()
        factory.return_value.stop.assert_called_once()
        self.assertIsNone(obj.active)
        self.assertFalse(obj.probe.record['returned'])

    def test_source_sample_on_existing_host_copy(self):
        from fault_injection.b3.service_tp_trace import sample
        from fault_injection.b3.service_tp_operand import prepare
        source=torch.arange(128,dtype=torch.bfloat16).reshape(1,-1)
        source[0,67]=-256
        raw=sample(source)
        observer=witness().probe
        item=prepare(source,1,128,capture=observer.source)
        record=item.source_sample
        self.assertEqual(record['words'],raw['words'])
        self.assertEqual(record['positions'],[i*127//63 for i in range(64)])
        self.assertEqual(record['peak'],'43800000')
        self.assertEqual(record['peak_index'],67)
        self.assertEqual(record['peak_word'],int(source.view(torch.int16)[0,67]))
        self.assertEqual(record['ptr'],source.data_ptr())
        self.assertNotEqual(record['ptr'],item.tensor.data_ptr())
        self.assertEqual(sample(source),raw)
        ordinary=prepare(source,1,128)
        self.assertIsNone(ordinary.source_sample)
        self.assertEqual(item.send_sha256,ordinary.send_sha256)
        self.assertTrue(torch.equal(item.tensor,ordinary.tensor))

    def test_capture_error_is_a_negative_vote(self):
        from fault_injection.b3.service_tp_operand import ballot, decide
        from types import SimpleNamespace
        group=SimpleNamespace(ranks=[0,1],rank_in_group=0)
        source=torch.ones((1,512),dtype=torch.bfloat16)
        def exchange(group, vote):
            self.assertEqual(vote,ballot(group.ranks,0,'tp',1,source.shape,False))
            return [vote,ballot(group.ranks,1,'tp',1,source.shape,True)]
        item,error=decide(source,group,'tp',1,1,512,True,exchange=exchange,
                          capture=Mock(side_effect=ValueError('sample failed')))
        self.assertIsNone(item)
        self.assertIn('sample failed',error)
        self.assertTrue((source==1).all())

    def test_no_implicit_capture(self):
        with self.assertRaisesRegex(ValueError, 'TP_PROFILE_SCOPE'):
            stage(Path('.'),Path('.'),tp_profile=True)
        fn=Mock(return_value='sent')
        with patch.object(probe,'recorder') as factory:
            result,_=SumReceipt(lambda t:t).invoke(fn,torch.ones(4),None)
        self.assertEqual(result,'sent')
        factory.assert_not_called()
        fn.assert_called_once()
