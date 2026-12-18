from copy import deepcopy
from types import SimpleNamespace as Box
import unittest
import os
from unittest.mock import patch

import torch

from dcatpfi_tools.service_dedicated_worker import scope,projection_adapter,ep_packets,grouped,snapshot_task
from dcatpfi_tools.service_ep_temporary import PacketSession
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_expert_binding import EP_INPUTS
from fault_injection.b3.service_expert_join import packets
from fault_injection.b3.service_expert_ownership import Placement
from fault_injection.b3.service_routed_inputs import RoutedInput
from test_v1_routed_packets import operands,spec
from test_ep_frames import item


class Packets(unittest.TestCase):
    def test_only_named_dp_expert_scope(self):
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-ep-inputs',DCAT_DEDICATED_DP='isolated-q4-2x1'):
            self.assertTrue(ep_packets() and grouped() and not snapshot_task())
            self.assertEqual(scope(),EP_INPUTS)
            self.assertEqual(len(scope()),6)
            self.assertEqual(projection_adapter().EP_FILTER,dict(module_glob='*.0.mlp.experts.routed_experts'))
            self.assertFalse(any(CONTRACTS[n].mode=='shared_int8' or CONTRACTS[n].persistent for n in scope()))
            os.environ['DCAT_DEDICATED_DP']='isolated-q4-1x2'
            with self.assertRaisesRegex(ValueError,'EP_PRODUCER_SCOPE'):
                scope()

    def test_adjacent_trial_has_one_operation_and_the_same_selection(self):
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-ep-previous',DCAT_DEDICATED_DP='isolated-q4-2x1'):
            self.assertTrue(ep_packets() and grouped() and not snapshot_task())
            self.assertEqual(len(scope()),1)
            name,=scope()
            self.assertIn(name,EP_INPUTS)
            self.assertEqual(CONTRACTS[name].mode,'previous')
            self.assertEqual(projection_adapter().EP_FILTER,dict(module_glob='*.0.mlp.experts.routed_experts'))
            os.environ['DCAT_DEDICATED_DP']='isolated-q4-1x2'
            with self.assertRaisesRegex(ValueError,'EP_PRODUCER_SCOPE'):
                scope()

    def test_all_modes_preserve_interior_hole(self):
        for name in EP_INPUTS:
            site,p,t,out=operands()
            p['spans']=[Span('one',0,1),Span('two',2,3)]
            out.dynamic_scale[1]=float('nan')
            t.hidden_states[1]=float('nan')
            r=RoutedInput(spec(CONTRACTS[name].mode),site,p,t,out,42,set(),
                          domain=(2,4,[(0,0),None,(1,0)]))
            self.assertEqual(r.rows.indices,(0,2))
            self.assertEqual(r.batch.previous,())
            self.assertTrue(torch.equal(r.packet[0][1],out.hidden_states[1]))
            self.assertEqual(r.packet[1][1].view(torch.int32),out.dynamic_scale[1].view(torch.int32))
            with self.assertRaisesRegex(ValueError,'EP_ORIGIN_DOMAIN'):
                RoutedInput(spec('transfer'),site,p,t,out,42,set(),domain=(2,4,[None]*3))

    def test_dummy_only_and_remote_only(self):
        for dummy in (True,False):
            site,p,t,out=operands()
            p['spans']=[] if dummy else [Span('remote',1,3)]
            r=RoutedInput(spec('previous'),site,p,t,out,42,set(),
                          domain=(2,4,[None]*3 if dummy else [None,(1,0),(1,1)]))
            self.assertEqual(r.batch.previous,() if dummy else ((0,1),))
            self.assertEqual(r.batch.slots,() if dummy else (1,0))

    def test_kernel_called_exactly_once(self):
        for kind in ('before','after','kernel'):
            staff=PacketSession.__new__(PacketSession)
            staff.first_failure=None
            staff.recovery_required=False
            staff.failures=0
            calls=[]
            def op(**kw):
                calls.append(True)
                if kind=='kernel':
                    raise ArithmeticError
                return 'real'
            def apply(base,*a):
                if kind!='before':
                    base()
                raise ValueError(kind)
            staff.call=dict(input=Box(apply=apply,pending=Box(unverified=kind!='before')))
            if kind=='kernel':
                with self.assertRaises(ArithmeticError):
                    staff.consume(op,(),{},True)
            else:
                self.assertEqual(staff.consume(op,(),{},True),'real')
            self.assertEqual((len(calls),staff.failures,staff.recovery_required),(1,1,kind!='before'))


def sample():
    layout=Placement.contiguous(epoch='abc',members=[4,9],experts=2)
    frames=[item(1,True),item(1)]
    parts=['1'*64,'2'*64]
    reports=[]
    for rank in range(2):
        reads=[dict(valid=1,skipped=3,changed=1,role=role,source_intact=True,
                consumer_reads=1,fused=role=='w13') for role in ('w13','w2')]
        ids=[[0,1],[0,1]]
        order=[(0,rank),(1,rank)]
        record=dict(frame=frames[rank],frame_hash=fingerprint(frames),extent=1,step=1,
                    calls=['w13','w2','combine','reduce_scatter'],returned=1,ids=ids,
                    sizes=[2],expanded=[0,0,1,1],bad_scores=[0],bad_prob=[0],
                    bad_input=[0],bad_output=[0] if rank==0 else [],order=fingerprint(order),
                    slots=fingerprint([1]),owners=fingerprint([(1,rank,rank)]),
                    previous=fingerprint([]),adjacent=0,reads=reads,part=parts[rank],parts=parts)
        reports.append(dict(steps=1,completed_steps=1,records=[record],epoch='a'*64,
            pending_join=True,placement=layout.identity,first_failure=None,open_step=False,
            recovery_required=False))
    return reports,layout


class Joined(unittest.TestCase):
    def check(self,reports,layout):
        return packets(reports,layout,[4,9],k=2,epoch='a'*64,mode='transfer')

    def test_receipt_is_not_a_hit(self):
        reports,layout=sample()
        result=self.check(reports,layout)
        self.assertEqual(result[0]['remote_to_idle'],1)
        for e in reports[0]['records'][0]['reads']:
            e['changed']=0
        clean=self.check(reports,layout)[0]
        self.assertEqual((clean['dispatch_steps'],clean['attempts']['hits'],clean['readers']),(1,0,2))

    def test_bad_slots_wrong_epoch_and_partial_rank(self):
        reports,layout=sample()
        for key,val in (('bad_scores',[1]),('slots',fingerprint([0])),('frame_hash','x'),
                        ('previous',fingerprint([[1,0]])),('adjacent',1),('reads',[])):
            bad=deepcopy(reports)
            bad[0]['records'][0][key]=val
            with self.assertRaises(ValueError,msg=key):
                self.check(bad,layout)
        reports[0]['epoch']='b'*64
        with self.assertRaises(ValueError):
            self.check(reports,layout)
        with self.assertRaises(ValueError):
            self.check(reports[1:],layout)
