"""Temporary W4 readers on a CPU replay of two native TP rows and two DP columns."""
import asyncio
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import time
from dataclasses import dataclass
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import test_expert_slots as slots
import test_ep_column_call as installed
from dcatpfi_tools import service_ep_stack_call as stack_call
from dcatpfi_tools.service_dedicated import PairedControl
from dcatpfi_tools.service_dedicated_worker import scope
from dcatpfi_tools.service_ep_frames import RUNNER
from fault_injection.b3.environment import fingerprint
from fault_injection.b3 import service_expert_binding as binding
from fault_injection.b3.service_expert_layers import decode_layers, encode_layers
from fault_injection.b3.service_snapshot_ownership import Owners
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_worker import RECIPES


@dataclass
class Dispatch:
    hidden_states:object
    dynamic_scale:object
    group_list:object
    group_list_type:int
    combine_metadata:object


class Replay(installed.Replay):
    def dispatch(self,token_dispatch_input):
        pkt=token_dispatch_input
        pkt.routing.pertoken_scale=None
        pkt.quant=NS(dispatch_with_quant=True,is_mxfp=False)
        pkt.hidden_states=torch.arange(1.,7.,dtype=torch.bfloat16)[:,None].expand(-1,self.hidden).contiguous()
        d=super().dispatch(pkt)
        return Dispatch(**vars(d))

    def first(self,**kw):
        self.calls.append('W13')
        return torch.full((len(kw['x']),4),3,dtype=torch.int8),torch.ones(len(kw['x']))


def frame(engine,shared=False):
    if engine:
        return dict(profile=False,dummy=True,counts=[1],requests=[fingerprint('dummy')],
                    total=1,slots=[],runner=RUNNER),[None]
    key=fingerprint('one')
    if shared:
        second=fingerprint('two')
        return dict(profile=False,dummy=False,counts=[2,1],requests=[key,second],total=3,slots=[31,23],
                    runner=RUNNER),[(key,0,17),(key,0,18),(second,0,0)]
    return dict(profile=False,dummy=False,counts=[3],requests=[key],total=3,slots=[31],
                runner=RUNNER),[(key,0,17+i) for i in range(3)]


class Pages:
    capacity=32

    def __init__(self,engine,shared):
        self.engine=engine
        self.shared=shared

    def publish(self,step,local):
        assert local==frame(self.engine,self.shared)[0] and step==1

    def consume(self,step,local,extent):
        from dcatpfi_tools.service_ep_frames import available
        self.publish(step,local)
        frames=[frame(i,self.shared)[0] for i in range(2)]
        return frames,*available(frames,[0,1],extent,capacity=self.capacity)

    def close(self):
        pass


class Stack(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,DCAT_EP_DETAIL='acceptance'))
        case=slots.ExpertScaleReview('test_ep4_gather_tensor_receipts')
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.column_env()
        view=asyncio.run(slots.startup(2))
        self.owners=Owners.bind(slots.merge_views([view]),view['identity'])
        self.inv=[]
        for i in range(4):
            (cache,runner,identity,_),_,_=slots.owner_fixture(2,i,view=view,sp=False,columns=True)
            self.inv.append(binding.Inventory(runner,identity,cache,sys.modules['torch_npu'],
                           names=binding.EP_ALL,ep_reader=stack_call.ColumnLayerSession,ep_layers=True))

    def visit(self,inv,name,epoch,early=False,*,invalid=False,shared=False):
        target=inv.targets[name]
        lease=binding.GroupedBinding(inv.runner,target,inv.ops)
        stamp=dict(service=self.owners.service,owner='owner',generation=1,action='enable')
        off=dict(stamp,action='disable')
        key=[self.owners.service,'owner',1,name]
        hold=dict(service=self.owners.service,stage='applied',operation='ops',action='enable',key=key)
        reader=NS(owner=NS(identity=inv.identity,runner=inv.runner,rank=inv.identity['rank']),
                  inventory=inv,sites={s.layer:s for s in inv.layers},column=inv.layers[0].module.moe_config.dp_group)
        with ExitStack() as stack:
            fixture=Replay(reader,stack,early=early,detail=os.getenv('DCAT_EP_DETAIL')=='acceptance')
            stack.enter_context(patch.object(stack_call,'local_schedule',
                    side_effect=lambda f,r,c:frame(fixture.engine,shared)))
            stack.enter_context(patch.object(torch.npu,'current_stream',return_value=NS(npu_stream=1),create=True))
            stack.enter_context(patch('dcatpfi_tools.service_dedicated_worker.environment',return_value=Path('.')))
            stack.enter_context(patch('dcatpfi_tools.service_dedicated_gate.read_record',return_value=hold))
            stack.enter_context(patch.object(inv.adapter,'page_class',return_value=Pages(fixture.engine,shared)))
            if invalid:
                fixture.ctx.moe_comm_type.name='MC2'
            before=lease.step('drained',stamp,name)
            self.assertTrue(before['ready'])
            self.assertTrue(lease.step('applied',stamp,name)['armed'])
            module=lease.live
            self.assertIs(module.spec,RECIPES[name])
            self.assertTrue(module.column_packets and lease.matches())
            self.assertEqual(module.epoch,epoch)
            try:
                for mlp in fixture.layers:
                    mlp.forward()
                    if invalid:
                        self.assertIn('EP_ROUTE_BRANCH',module.first_failure)
                        self.assertEqual(fixture.calls,['W13','W2','merge'])
                        return
                    self.assertFalse(module.first_failure,module.first_failure)
                self.assertEqual(fixture.calls,['W13','W2','merge']*len(fixture.layers))
                r=module.report()
                self.assertFalse(r['first_failure'],r['first_failure'])
            finally:
                with self.assertRaisesRegex(ValueError,'D032_WRONG_BINDING'):
                    lease.step('drained',dict(off,owner='other'),name)
                self.assertTrue(lease.step('drained',off,name)['ready'])
                end=lease.step('applied',off,name)
                self.assertTrue(end['idle_audit'] and end['bytes_verified'])
                self.assertEqual(end['operands'],before['unmodified'])
                self.assertEqual(lease.audit()['hooks'],0)
            self.assertFalse(module.pins)
            self.assertIsNone(module.pages)
            self.assertEqual(r,end['final'])
            return r,before['unmodified']

    def test_scope(self):
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-ep-stack',DCAT_DEDICATED_DP='isolated-q4-2x2'):
            self.assertEqual(scope(),binding.EP_ALL)
            self.assertTrue(all(not CONTRACTS[x].persistent for x in scope()))
            os.environ['DCAT_DEDICATED_DP']='isolated-v41-2x8'
            with self.assertRaises(ValueError):
                scope()

    def test_unsupported_path(self):
        work=self.inv[0]
        name=binding.EP_ALL[0]
        epoch=fingerprint([[self.owners.service,'owner',1,name],'ops',work.placement.identity])
        self.visit(work,name,epoch,invalid=True)

    def cycle(self,name,early=False,shared=False):
        controller=PairedControl.__new__(PairedControl)
        controller.members=self.owners.members
        controller.pair=('q4',2)
        controller.ep_layers=controller.ep_temporary=True
        controller.layer_paths=[s.path for s in self.inv[0].layers]
        controller.topk=8
        controller.identity=[i.identity for i in self.inv]
        controller.owners=self.owners
        controller.layout=self.inv[0].placement
        controller.current=dict(key=[self.owners.service,'owner',1,name],name=name)
        controller.held=[]
        epoch=fingerprint([controller.current['key'],'ops',controller.layout.identity])
        rows=[]
        boots=dict(zip(map(str,self.owners.members),self.owners.boots))
        targets={name:{str(inv.identity['rank']):inv.targets[name].facts['witness'] for inv in self.inv}}
        with tempfile.TemporaryDirectory() as td:
            path=Path(td).resolve()/'allow.json'
            path.write_text(json.dumps(dict(scope='isolated-development',boots=boots,targets=targets,
                                            expires=int(time.time()+300))))
            if os.name!='nt':
                path.chmod(0o400)
            with patch.dict(os.environ,DCAT_SERVICE_TRIAL_FILE=str(path)):
                facts={str(inv.identity['rank']):inv.resolve(name,boots)[0] for inv in self.inv}
                self.assertEqual(len({v['permit'] for v in facts.values()}),1)
                with self.assertRaisesRegex(ValueError,'SERVICE_TRIAL_GROUP'):
                    self.inv[0].resolve(name,dict(boots,bad='stale'))
        for inv in self.inv:
            r,origin=self.visit(inv,name,epoch,early,shared=shared)
            controller.held.append(dict(operation='ops',unmodified=origin,
                                        rank=inv.identity['rank'],boot=inv.identity['boot']))
            rows.append(dict(rank=inv.identity['rank'],boot=inv.identity['boot'],report=r))
        def check(held):
            return binding.prepared_shards(held,facts,self.owners.members,route_owners=self.owners,column_name=name)
        self.assertTrue(check(controller.held))
        self.assertFalse(check(controller.held[:-1]))
        self.assertFalse(check(controller.held[::-1]))
        output=deepcopy(rows)
        controller.join_ep(output,'report')
        for w in output:
            r=w['report']
            self.assertFalse(r['first_failure'],r['first_failure'])
            self.assertEqual(len(r['column_returns']),len(controller.layer_paths))
            self.assertEqual(r['active_pairs'],6*len(controller.layer_paths))
            for e in r['column_returns'].values():
                self.assertEqual(bool(e['sampled']['tp_sum_words']),bool(r['records']))
        self.assertEqual(output[-1]['report']['remote_to_idle'],6*len(controller.layer_paths))
        for item in output:
            r=item['report']
            if CONTRACTS[name].mode=='shared_int8':
                self.assertEqual(bool(r['attempts']['hits']),shared)
            if CONTRACTS[name].mode=='transfer':
                self.assertEqual(r['attempts']['hits'],len(controller.layer_paths))
        return rows,controller

    def test_ordinary_rolling_counts_without_route_history(self):
        name=next(n for n in binding.EP_ALL if CONTRACTS[n].mode=='saturation')
        with patch.dict(os.environ,DCAT_EP_DETAIL=''):
            rows,ctl=self.cycle(name)
        ctl.join_ep(rows,'report')
        for row in rows:
            report=row['report']
            self.assertFalse(report['first_failure'],report['first_failure'])
            self.assertEqual(report['records'],[])
            self.assertEqual(report['completed_steps'],1)
            self.assertEqual(report['attempts']['attempts'],len(ctl.layer_paths))
            self.assertFalse(report['sample_complete'])
        self.assertEqual(sum(x['report']['active_pairs'] for x in rows),3*8*len(ctl.layer_paths))
        self.assertGreater(sum(x['report']['remote_to_idle'] for x in rows),0)

    def test_transfer(self):
        name=next(n for n in binding.EP_ALL if CONTRACTS[n].mode=='transfer')
        rows,ctl=self.cycle(name)
        paths=ctl.layer_paths
        rank=rows[0]['rank']
        for fault in ('worker','tail','gate','sequence','frame','read','missing','drift'):
            bad=deepcopy(rows)
            report=bad[0]['report']
            visits=decode_layers(report,rank,paths)
            record=visits[0][0]
            e=record['edges']
            if fault=='worker':
                e['rank']=rows[1]['rank']
            elif fault=='tail':
                e['tp_tail']['members'].reverse()
            elif fault=='gate':
                e['selector_input']=fingerprint('wrong')
            elif fault=='sequence':
                e['returned'][0]=None
            elif fault=='frame':
                e['source'][0][-1]=fingerprint('missing')
            elif fault=='read':
                record['reads'][0]['source_intact']=False
            elif fault=='missing':
                del record['edges']
            elif fault=='drift':
                visits[-1][0]['edges']['source'][1][2]+=1
            report.update(encode_layers(report['epoch'],rank,paths,visits))
            ctl.join_ep(bad,'report')
            self.assertTrue(all(r['report']['first_failure'] and not r['report']['readers']
                                for r in bad),fault)

    def test_resigned_selector(self):
        name=next(n for n in binding.EP_ALL if CONTRACTS[n].mode=='transfer')
        rows,ctl=self.cycle(name)
        data=[decode_layers(r['report'],r['rank'],ctl.layer_paths)[0][0] for r in rows]
        for key,change,reason in (('logical_sets',fingerprint('reordered'),'EP_ROUTE_TOPK'),
                                  ('valid_local_pairs',5,'EP_STACK_LOCAL'),
                                  ('valid_by_engine',[0,3],'EP_STACK_LOCAL')):
            stale=deepcopy(data)
            for row in stale:
                fact=row['edges']
                fact[key]=change
                fact.pop('observation')
                fact['observation']=fingerprint(dict(fact,**{k:row[k] for k in (
                    'step','extent','part','parts','ids','sizes','expanded',
                    'bad_scores','bad_prob','bad_input','bad_output')}))
            with self.assertRaisesRegex(ValueError,reason):
                stack_call.review_step(ctl.owners,ctl.layout,stale,path=ctl.layer_paths[0],
                      layer=0,step=1,epoch=rows[0]['report']['epoch'],name=name,k=8)

    def test_clean_preserves_each_ordered_prefix(self):
        from fault_injection.b3.service_expert_layers import reference_clean,check_prefix
        rows,ctl=self.cycle(binding.EP_SHARED[0],early=True,shared=True)
        ctl.join_ep(rows,'report')
        key=ctl.current['key']
        src=[]
        dst=[]
        for i,row in enumerate(rows):
            common=dict(rank=row['rank'],boot=row['boot'],engine=i//2,ok=True)
            src.append(dict(common,run=key[0],binding=key,report=row['report']))
            dst.append(dict(common,service=key[0],owner=key[1],generation=key[2],name=key[3],
                            binding=None,final=row['report']))
        evidence=dict(prepared_workers=src,applied=dst)
        compact=reference_clean(evidence,members=ctl.members)
        for before,after in zip(compact['prepared_workers'],dst,strict=True):
            check_prefix(before['report'],after['final'],before['rank'],referenced=True)
        with self.assertRaises(ValueError):
            reference_clean(evidence,members=ctl.members[::-1])
        with self.assertRaises(ValueError):
            reference_clean(dict(evidence,applied=dst[:-1]),members=ctl.members)
        stale=deepcopy(dst)
        stale[3]['generation']+=1
        with self.assertRaises(ValueError):
            reference_clean(dict(evidence,applied=stale),members=ctl.members)

    def test_shared(self):
        self.cycle(binding.EP_SHARED[0],early=True,shared=True)
        self.cycle(binding.EP_SHARED[0])

    def test_other_temporaries(self):
        for n in binding.EP_INPUTS:
            if CONTRACTS[n].mode!='transfer':
                with self.subTest(name=n):
                    self.cycle(n)
