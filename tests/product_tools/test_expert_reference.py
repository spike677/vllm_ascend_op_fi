"""CPU negatives for a read-only observation, without a permit or a weight copy."""
import threading
from types import SimpleNamespace as NS
import unittest

import torch

from dcatpfi_tools.service_ep_reference import Trace
from fault_injection.b3.service_expert_storage import split_inventory
from fault_injection.b3.service_projection_binding import layout


class Inventory(unittest.TestCase):
    def test_aliased_and_oversized(self):
        raw=torch.empty(131073,dtype=torch.int64)
        views=[raw,raw[1:]]
        pin=NS(path='mlp.experts.routed_experts',check_live=lambda *_:None,pointers=[
            (f'w13_weight_scale_list.{i}',v,layout(v)) for i,v in enumerate(views)])
        cache=NS(logical=[('experts',0)],pins={('experts',0):pin},model=object(),prefix='model.layers')
        a=split_inventory(cache,lambda _:2)
        self.assertEqual(a['weight_scale']['oversized'],1)
        self.assertEqual(a['shared_backings'],1)
        entries=list(a['layout'][0]['fields'].values())
        self.assertEqual([r['storage'] for r in entries],[0,0])
        self.assertEqual([r['offset'] for r in entries],[0,1])
        self.assertTrue(all(e['exceeds_object'] for e in entries))
        self.assertNotIn(str(raw.data_ptr()),str(a))
        self.assertFalse(a['executable'])

    def test_unknown_layer(self):
        x=('experts',9)
        a=split_inventory(NS(logical=[x],pins={},rejected={x:'NO_LOCAL_WEIGHT'}),None)
        self.assertEqual(a['unresolved'],[dict(layer=9,reason='NO_LOCAL_WEIGHT')])
        self.assertEqual(a['layout'],[])


class Witness(unittest.TestCase):
    def setUp(self):
        t=self.t=Trace(NS(thread=threading.get_ident(),logical=3,inv=NS(replay_plan=None),runner=NS()))
        t.rows.spans=lambda *args:[NS(start=0,stop=2)]
        comm=NS()
        t.sites[0]=NS(start=2,stop=4,k=1,comm=comm,experts=4)
        t.extra=NS(moe_comm_method=comm)
        t.parent.frame=object()
        self.selected=(torch.ones(2,1),torch.tensor([[1],[3]]))

    def test_stale_comm(self):
        t=self.t
        t.extra.moe_comm_method=NS()
        with self.assertRaisesRegex(ValueError,'ACTUAL_SELECTOR'):
            t.selection(0,(),{},self.selected)

    def test_partial_selection(self):
        t=self.t
        t.rows.spans=lambda *_:[NS(start=0,stop=1)]
        with self.assertRaisesRegex(ValueError,'VALID_ROWS'):
            t.selection(0,(),{},self.selected)

    def test_second_selection_does_not_complete_first(self):
        t=self.t
        t.selection(0,(),{},self.selected)
        with self.assertRaisesRegex(ValueError,'OVERLAPPED'):
            t.selection(0,(),{},self.selected)
        self.assertFalse(t.result()['complete'])

    def test_observer_failure_does_not_replay_call(self):
        t=self.t
        calls=[]
        def op(index):
            calls.append(index)
            return index+1
        def bad(*_):
            raise ValueError('V1_BAD')
        for i in range(2):
            self.assertEqual(t.intercept(bad,op,i),i+1)
        self.assertEqual(calls,[0,1])
        self.assertEqual(t.failure['detail'],'V1_BAD')
        self.assertFalse(t.result()['complete'])

    def test_source_and_local_ranges(self):
        t=self.t
        t.selection(0,(),{},self.selected)
        mod=t.site.module=NS(ascend_expert_map=torch.tensor([-1,-1,0,1]))
        dispatch=t.site.comm.token_dispatcher=object()
        inp=NS(routing=NS(expert_map=mod.ascend_expert_map,apply_router_weight_on_input=False,
                          global_redundant_expert_num=0),topk_weights=self.selected[0],
               topk_ids=self.selected[1])
        md=NS(expanded_row_idx=torch.tensor([1,0]),topk_weights=torch.tensor([[0.],[1.]]))
        out=NS(combine_metadata=md,group_list_type=1,group_list=torch.tensor([0,1]),
               dynamic_scale=torch.ones(2),hidden_states=torch.zeros(2,8,dtype=torch.int8))
        kw=dict(token_dispatch_input=inp)
        t.observed_dispatch(dispatch,(),kw,out)
        self.assertEqual(t.call['plan'].local_order,((1,0),))
        self.assertNotIn('projected',t.call)
        with self.assertRaisesRegex(ValueError,'DISPATCHER_CHANGED'):
            t.observed_dispatch(object(),(),kw,out)
        self.assertFalse(t.result()['complete'])
        self.assertIsNone(t.call)
