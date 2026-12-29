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


class FourWorkerJoin(unittest.TestCase):
    def setUp(self):
        from fault_injection.b3.service_expert_join import GatherColumns, column_binding
        from fault_injection.b3.service_snapshot_ownership import Owners
        tp=((11,5),(4,12))
        ep=(5,4,12,11)
        boots=tuple(fingerprint(i) for i in range(4))
        self.owners=Owners('run',tp,ep,boots,(11,5,4,12),(0,1,0,1))
        self.table=Placement.contiguous(epoch='map',members=ep,experts=4)
        self.identities=[]
        for i,r in enumerate(self.owners.members):
            engine,col=divmod(i,2)
            rep=dict(profile='q4',run='run',rank=r,engine=engine,tp=list(tp[engine]),
                     ep=list(ep),dp=[team[col] for team in tp],world=list(self.owners.world),worker_rank=col)
            self.identities.append(dict(rank=r,boot=boots[i],replica=rep,profile='q4',
                  tp=rep['tp'],ep=list(ep),capacity=32,runtime=dict(capacity=32)))
        self.columns=GatherColumns(self.owners,self.identities)
        self.reports=[]
        for i,identity in enumerate(self.identities):
            engine,col=divmod(i,2)
            frames=[item(2,True),dict(item(2),requests=['b'*64,'c'*64],slots=[31-col,6],counts=[1,1])]
            expert=ep.index(identity['rank'])
            domain=dict(engine=1,members=2,tokens=2,local=2,codes=2,scales=2,changed=2,scale_bits=1234)
            reads=[dict(valid=2,skipped=14,changed=2 if gate else 0,role='w13' if gate else 'w2',
                       reason=None if gate else 'FUSED_SOURCE_UNEXPOSED',source_intact=True,
                       consumer_reads=1,fused=gate) for gate in (True,False)]
            reads[0].update(domains=[domain],codes=2,scales=2)
            record=dict(frame=frames[engine],frame_hash=fingerprint(frames),extent=2,step=1,
                calls=['w13','w2','combine','reduce_scatter'],returned=2,ids=[list(range(4))]*4,
                sizes=[4],expanded=[i for i in range(4) for _ in range(4)],
                bad_scores=[0,1],bad_prob=[0],bad_input=[],bad_output=[1] if not engine else [],
                order=fingerprint([(j,expert) for j in range(4)]),slots=fingerprint([2,3]),
                owners=fingerprint([(j,expert,expert) for j in (2,3)]),previous=fingerprint([]),
                adjacent=0,reads=reads,part=str(engine)*64,parts=['0'*64,'1'*64],
                column_binding=column_binding(identity))
            self.reports.append(dict(steps=1,completed_steps=1,records=[record],epoch='e'*64,
                pending_join=True,placement=self.table.identity,first_failure=None,open_step=False,
                recovery_required=False))

    def review(self):
        return packets(self.reports,self.table,self.owners.members,k=4,epoch='e'*64,
                       mode='shared_int8',columns=self.columns)

    def test_ep_order_is_independent_of_tp_order_and_requests_are_not_doubled(self):
        rows=self.review()
        self.assertEqual(sum(r['active_pairs'] for r in rows),8)
        self.assertEqual([r['remote_to_idle'] for r in rows],[2,2,0,0])
        self.assertEqual([r['from_peer'] for r in rows],[2,2,0,0])
        self.assertEqual([r['experts_seen'] for r in rows],[[3],[0],[1],[2]])
        self.assertTrue(all(r['attempts']['consumed']==1 for r in rows))
        self.assertTrue(all(r['per_engine']=={1:2} for r in rows))
        with self.assertRaisesRegex(ValueError,'EP_SUMMARY_MEMBERS'):
            packets(self.reports,self.table,self.owners.members,k=4,epoch='e'*64,mode='shared_int8')

    def test_controller_checks_layer_receipts_without_granting_an_activation(self):
        from dcatpfi_tools.service_dedicated import PairedControl
        from fault_injection.b3.service_expert_binding import EP_SHARED
        from fault_injection.b3.service_expert_layers import encode_layers
        paths=['one','two']
        ctl=PairedControl.__new__(PairedControl)
        ctl.ep_temporary=ctl.ep_layers=True
        ctl.layer_paths=paths
        ctl.layout=self.table
        ctl.topk=4
        ctl.owners=self.owners
        ctl.identity=self.identities
        ctl.members=self.owners.members
        ctl.current=dict(key=['run','owner',1,EP_SHARED[0]],name=EP_SHARED[0])
        ctl.held=[]
        rows=[]
        epoch=fingerprint([ctl.current['key'],'op',self.table.identity])
        for r,boot,rep in zip(ctl.members,self.owners.boots,self.reports,strict=True):
            ticket=fingerprint((r,boot))
            ctl.held.append(dict(unmodified=dict(ticket=ticket),operation='op'))
            layers=[rep['records'] for _ in paths]
            row=dict(rep,paths=paths,epoch=epoch,ticket=ticket,**encode_layers(epoch,r,paths,layers))
            rows.append(dict(rank=r,boot=boot,report=row))
        verified=deepcopy(rows)
        ctl.join_ep(verified,'report')
        self.assertEqual([r['report']['remote_to_idle'] for r in verified],[4,4,0,0])
        self.assertTrue(all(r['report']['attempts']['consumed']==2 for r in verified))
        for label in ('stale','missing','ticket','column'):
            bad=deepcopy(rows)
            held=ctl.held
            if label=='stale':
                bad[-1]['boot']='stale'
            elif label=='missing':
                ctl.held=held[:-1]
            elif label=='ticket':
                bad[-1]['report']['ticket']=bad[0]['report']['ticket']
            else:
                bad[-1]['report']['frames']=bad[0]['report']['frames']
            ctl.join_ep(bad,'report')
            self.assertTrue(all(r['report']['first_failure'] and r['report']['attempts']['failed']==1
                            and not r['report']['readers'] for r in bad),label)
            ctl.held=held

    def test_refuse_changed_column_worker_or_slot(self):
        for key,value,why in [('column_binding','0'*64,'COLUMN_TRANSFER'),
                              ('parts',['1'*64,'0'*64],'COLUMN_TRANSFER'),
                              ('frame_hash','f'*64,'PACKET_SOURCES'),
                              ('bad_prob',[2],'INVALID_BUSINESS'),
                              ('slots',[32,5],'COLUMN_SLOT'),
                              ('requests',['e'*64,'c'*64],'COLUMN_TP_DRIFT')]:
            last=self.reports[-1]['records'][0]
            where=last['frame'] if key in ('slots','requests') else last
            prior=where[key]
            where[key]=value
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,why):
                self.review()
            where[key]=prior
        self.reports.pop()
        with self.assertRaisesRegex(ValueError,'EP_INCOMPLETE'):
            self.review()

    def test_ambiguous_source_or_cross_service_membership(self):
        from fault_injection.b3.service_expert_join import GatherColumns
        for rep in self.reports[:2]:
            r=rep['records'][0]
            r['frame']=dict(item(2),requests=['b'*64])
        with self.assertRaisesRegex(ValueError,'COLUMN_DUPLICATE_REQUEST'):
            self.review()
        self.identities[-1]['replica']['run']='replacement'
        with self.assertRaisesRegex(ValueError,'SNAPSHOT_OWNERSHIP'):
            GatherColumns(self.owners,self.identities)

    def test_physical_token_receipts_do_not_let_one_choice_span_two_engines(self):
        from fault_injection.b3.service_expert_exchange import _source
        tp=self.owners.tp
        rows={r:dict(source=[[fingerprint('request'),0,i,fingerprint(i)]])
              for i,team in enumerate(tp) for r in team}
        with self.assertRaisesRegex(ValueError,'EP_SOURCE_CONFLICT'):
            _source(tp,rows)
        for r in tp[1]:
            rows[r]['source'][0][1]=1
        self.assertEqual(set(_source(tp,rows)),{(0,0),(1,0)})
        rows[tp[1][0]]['source'][0][1]=2
        with self.assertRaisesRegex(ValueError,'EP_SOURCE_TP_DRIFT'):
            _source(tp,rows)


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
