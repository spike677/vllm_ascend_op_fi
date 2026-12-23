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
from dcatpfi_tools import service_ep_stack_call as stack_call, service_ep_route_call as route_call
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

    def __init__(self,engine,shared,rounds=2):
        self.rounds=rounds
        self.engine=engine
        self.shared=shared

    def publish(self,step,local):
        assert local==frame(self.engine,self.shared)[0] and 1<=step<=self.rounds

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
        self.view=view
        self.configure(binding.EP_ALL,stack_call.ColumnLayerSession)

    def configure(self,names,adapter):
        view=self.view
        self.inv=[]
        for i in range(4):
            (cache,runner,identity,_),_,_=slots.owner_fixture(2,i,view=view,sp=False,columns=True)
            self.inv.append(binding.Inventory(runner,identity,cache,sys.modules['torch_npu'],
                           names=names,ep_reader=adapter,ep_layers=True))

    def visit(self,inv,name,epoch,early=False,*,invalid=False,shared=False,declared=False,route_steps=2):
        target=inv.targets[name]
        lease=binding.GroupedBinding(inv.runner,target,inv.ops)
        if declared:
            from fault_injection.b3.service_text_plan import TextSession
            session=TextSession.select(name,lease)
            self.assertEqual(tuple(session.branches),(CONTRACTS[name].role.key,))
            self.assertEqual(session.plan.policy.method,'temporary_route')
            def step(stage,stamp,key):
                return session.worker_step(stage,stamp,key,operation='ops')
        else:
            step=lease.step
        stamp=dict(service=self.owners.service,owner='owner',generation=1,action='enable')
        off=dict(stamp,action='disable')
        key=[self.owners.service,'owner',1,name]
        hold=dict(service=self.owners.service,stage='applied',operation='ops',action='enable',key=key)
        reader=NS(owner=NS(identity=inv.identity,runner=inv.runner,rank=inv.identity['rank']),
                  inventory=inv,sites={s.layer:s for s in inv.layers},column=inv.layers[0].module.moe_config.dp_group)
        with ExitStack() as stack:
            fixture=Replay(reader,stack,early=early,detail=os.getenv('DCAT_EP_DETAIL')=='acceptance')
            routing=name in binding.ROUTE_NAMES
            stack.enter_context(patch.object(route_call if routing else stack_call,'local_schedule',
                    side_effect=lambda f,r,c:frame(fixture.engine,shared)))
            stack.enter_context(patch.object(torch.npu,'current_stream',return_value=NS(npu_stream=1),create=True))
            stack.enter_context(patch('dcatpfi_tools.service_dedicated_worker.environment',return_value=Path('.')))
            stack.enter_context(patch('dcatpfi_tools.service_dedicated_gate.read_record',return_value=hold))
            stack.enter_context(patch.object(inv.adapter,'page_class',return_value=Pages(fixture.engine,shared,route_steps)))
            if invalid:
                fixture.ctx.moe_comm_type.name='MC2'
            before=step('drained',stamp,name)
            self.assertTrue(before['ready'])
            self.assertTrue(step('applied',stamp,name)['armed'])
            module=lease.live
            self.assertIs(module.spec,RECIPES[name])
            self.assertTrue((isinstance(module,route_call.RouteLayers) if routing else module.column_packets)
                            and lease.matches())
            self.assertEqual(module.epoch,epoch)
            try:
                rounds=route_steps if routing else 1
                for j,mlp in enumerate(fixture.layers*rounds):
                    if j==len(fixture.layers):
                        first=module.report()
                        self.assertEqual(first['completed_steps'],1)
                        self.assertIsNone(first['first_failure'])
                    mlp.forward()
                    if invalid:
                        self.assertIn('EP_ROUTE_BRANCH',module.first_failure)
                        self.assertEqual(fixture.calls,['W13','W2','merge'])
                        return
                    self.assertFalse(module.first_failure,module.first_failure)
                self.assertEqual(fixture.calls,['W13','W2','merge']*len(fixture.layers)*rounds)
                r=module.report()
                self.assertFalse(r['first_failure'],r['first_failure'])
            finally:
                if declared:
                    self.assertEqual(session.worker_status(),r)
                with self.assertRaisesRegex(ValueError,'COMBINED_BINDING' if declared else 'D032_WRONG_BINDING'):
                    step('drained',dict(off,owner='other'),name)
                self.assertTrue(step('drained',off,name)['ready'])
                end=step('applied',off,name)
                if declared:
                    self.assertTrue(session.audit()['idle_audit'])
                    with self.assertRaisesRegex(ValueError,'COMBINED_STALE'):
                        step('drained',stamp,name)
                self.assertTrue(end['idle_audit'] and end['bytes_verified'])
                self.assertEqual(end['operands'],before['unmodified'])
                self.assertEqual(lease.audit()['hooks'],0)
            self.assertFalse(module.pins)
            self.assertIsNone(module.pages)
            self.assertEqual(r,end['final'])
            return r,before['unmodified']

    def test_declared_role_cycle(self):
        self.configure(binding.ROUTE_NAMES,route_call.RouteLayers)
        for name in binding.ROUTE_NAMES:
            ctl,_,joined=self.cycle(name,declared=True)
            self.assertEqual([r['rank'] for r in joined],list(ctl.members))
            self.assertTrue(all(r['report']['completed_steps']==2 and not r['report']['first_failure']
                                and not r['report']['pending_join'] for r in joined))
            self.route_transfer(ctl,name,joined)

    def test_paged_declared_routes_preserve_all_layers_and_binding(self):
        from fault_injection.b3 import service_expert_pages as pages, service_expert_layers as layers
        from dcatpfi_tools import service_ep_wire as wire
        from tools.service_validation import ep_route_review as review
        self.configure(binding.ROUTE_NAMES,route_call.RouteLayers)
        for mod,key in ((pages,'PAGE_BYTES'),(wire,'PAGE_BYTES'),(layers,'WIRE_PER_WORKER')):
            self.enterContext(patch.object(mod,key,24*1024))
        for name in binding.ROUTE_NAMES:
            ctl,rows,joined=self.cycle(name,declared=True)
            values=[row['report'] for row in joined]
            self.assertTrue(all(len(r['route_pages'])>1 and 'column_pages' not in r
                                and r['sample_complete'] for r in values))
            self.assertEqual(review.last_read(values,joined,values,owners=self.owners,layout=ctl.layout,
                             k=ctl.topk,epoch=values[0]['epoch'],name=name,paths=ctl.layer_paths),0)
            self.route_transfer(ctl,name,joined)
            for mutation in ('missing','reorder','other','mixed'):
                invalid=deepcopy(rows)
                report=invalid[1]['report']
                if mutation=='missing':
                    report.pop('route_pages')
                elif mutation=='reorder':
                    report['route_pages'].reverse()
                elif mutation=='other':
                    report['column_pages']=report.pop('route_pages')
                else:
                    report['column_pages']=report['route_pages']
                ctl.join_ep(invalid,'report')
                self.assertTrue(all(r['report']['first_failure'] for r in invalid))

    def route_transfer(self,ctl,name,joined):
        import io
        from dcatpfi_tools import service_ep_wire as wire
        ids=[dict(rank=r['rank'],boot=r['boot']) for r in joined]
        key=ctl.current['key']
        stamp=dict(service=key[0],owner=key[1],generation=key[2],action='disable')
        active=dict(name=name,owner=key[1],key=key)
        status=dict(exit_code=0,active_key=active,service=key[0],identity=ids,ranks=[
            dict(rank=x['rank'],ok=True,value=dict(recipe=dict(name=name),owner=key[1],
                 report=x['report'])) for x in joined])
        meta=[dict(x,**stamp,name=name,ok=True,operation='off') for x in ids]
        clean=dict(exit_code=0,active_key=None,outcome='applied',recovery_proven=True,
            ranks=[dict(d,stage='verify') for d in meta],evidence=dict(profile='exclusive-q4',
            name=name,stamp=stamp,operation='off',
            prepared_workers=[dict(x,ok=True,binding=key) for x in joined],
            applied=[dict(d,stage='applied',final=x['report']) for d,x in zip(meta,joined,strict=True)]))
        for action,data in [('status',status),('clean',clean)]:
            raw=wire._json(data)
            chunks=wire.segments(action,raw,len(raw)-1,routing=True)
            header,*parts=chunks
            pages=sum(len(x['report'].get('route_pages',[1])) for x in joined)
            self.assertEqual(len(parts),pages*(1 if action=='status' else 2))
            if pages>len(ids):
                with self.assertRaises(ValueError):
                    wire.read_pages(io.BytesIO(b''.join(parts[::-1])),action,json.loads(header),len(raw)-1)
                with self.assertRaises(ValueError):
                    wire.segments(action,raw,len(raw)-1,routing=False)
            self.assertEqual(wire._json(wire.read_pages(io.BytesIO(b''.join(parts)),action,json.loads(header),
                                                       len(raw)-1)),raw)
            with self.assertRaises(ValueError):
                wire.read_pages(io.BytesIO(b''.join(parts[:-1])),action,json.loads(header),len(raw)-1)
        status['identity'][0]['boot']='different'
        with self.assertRaises(ValueError):
            wire.segments('status',wire._json(status),8<<20,routing=True)
        clean['evidence']['applied'][0]['operation']='other'
        with self.assertRaises(ValueError):
            wire.segments('clean',wire._json(clean),8<<20,routing=True)

    def test_routing_layers(self):
        self.configure(binding.ROUTE_NAMES,route_call.RouteLayers)
        for name in binding.ROUTE_NAMES:
            for early in (False,True):
                ctl,rows,joined=self.cycle(name,early)
                from tools.service_validation import ep_route_review as review
                values=[item['report'] for item in joined]
                args=dict(owners=self.owners,layout=ctl.layout,k=ctl.topk,epoch=values[0]['epoch'],
                          name=name,paths=ctl.layer_paths)
                self.assertEqual(review.last_read(values,joined,values,**args),0)
                for path,by_rank in review.layer_records(dict(zip(self.owners.members,values)),ctl.layer_paths):
                    traffic=review._traffic(list(by_rank.values()),self.owners,ctl.layout,ctl.topk)
                    self.assertEqual(sum(v[0] for v in traffic.values()),48)
                for faulty in (rows[:-1],rows[::-1]):
                    copy=deepcopy(faulty)
                    ctl.join_ep(copy,'report')
                    self.assertTrue(all(w['report']['first_failure'] for w in copy))
                bad=deepcopy(rows)
                bad[0]['report']['frames'].pop()
                ctl.join_ep(bad,'report')
                self.assertTrue(all(w['report']['first_failure'] for w in bad))

    def test_declared_routes_continue_after_prefix(self):
        from tools.service_validation import ep_route_review as review
        from fault_injection.b3.service_expert_join import SAMPLE_STEPS
        self.layered=[]
        self.configure(binding.ROUTE_NAMES,route_call.RouteLayers)
        n=SAMPLE_STEPS+2
        for name in binding.ROUTE_NAMES:
            ctl,_,joined=self.cycle(name,declared=True,route_steps=n)
            reports=[row['report'] for row in joined]
            paths=ctl.layer_paths
            self.assertGreater(len(paths),1)
            self.assertEqual(review.last_read(reports,joined,reports,owners=self.owners,
                      layout=ctl.layout,k=ctl.topk,epoch=reports[0]['epoch'],name=name,paths=paths),0)
            reads=0
            retained=[len(rep['records']) for rep in reports]
            common=min(retained)
            self.assertGreater(common,0)
            for rep,count in zip(reports,retained,strict=True):
                self.assertEqual(rep['retained_steps'],count)
                if count!=SAMPLE_STEPS:
                    self.assertEqual(count,1)  # Last prefix actually published in visit().
                    self.assertIn(rep.get('detail_limit'),('EP_LAYER_RAW','EP_LAYER_BUDGET',
                                                         'EP_PAGE_DATA','EP_PAGE_BUDGET'))
                self.assertFalse(rep['sample_complete'])
                self.assertEqual(rep['replayed_steps'],common)
                for path,stream in zip(paths,rep['stream'],strict=True):
                    self.assertEqual(stream['completed'],n)
                    detail=rep['by_path'][path]
                    self.assertEqual(detail['active_pairs'],6*n)
                    self.assertEqual(detail['attempts']['consumed'],stream['hits'])
                    self.assertEqual(detail['readers'],2*n+stream['selector_reads'])
                    reads+=detail['readers']
            self.route_transfer(ctl,name,joined)
            self.layered.append(dict(internal=name,completed=n,replayed=common,retained=retained,
                limits=[r.get('detail_limit') for r in reports],
                paths=paths,members=ctl.members,reads=reads,active=sum(r['active_pairs'] for r in reports),
                to_idle=sum(r['remote_to_idle'] for r in reports),hits=sum(r['attempts']['hits'] for r in reports)))

    def test_route_prefix_and_live_four_member_totals(self):
        from tools.service_validation import ep_route_review as review
        from fault_injection.b3 import service_expert_join as join
        self.configure(binding.ROUTE_NAMES,route_call.RouteLayers)
        with patch.object(join,'SAMPLE_STEPS',1):
            for name in binding.ROUTE_NAMES:
                ctl,raw,joined=self.cycle(name)
                reports=[row['report'] for row in joined]
                args=dict(owners=self.owners,layout=ctl.layout,k=ctl.topk,epoch=reports[0]['epoch'],
                          name=name,paths=ctl.layer_paths)
                self.assertEqual(review.last_read(reports,joined,reports,**args),0)
                query=dict(ranks=[dict(value=dict(report=r)) for r in reports])
                hits=[r['attempts']['hits'] for r in reports]
                read=[r['readers'] for r in reports]
                state=dict(waves=[dict(hits=hits,calls=hits,images=read)],images=read)
                result=review._sampled_waves(state,lambda tag:query,'run',
                        dict(name=name,version=CONTRACTS[name].version),dict(k=ctl.topk,filter={}),
                        None,reports,self.owners,ctl.layout,args['epoch'],ctl.layer_paths)
                self.assertEqual((result['completed_steps'],result['replayed_steps']),(2,1))
                self.assertFalse(result['full_replay'] or result['selection_change_proven'])
                self.assertEqual(result['waves'][0]['valid_tokens'],6)
                self.assertEqual([r['remote_to_idle'] for r in reports],
                                 [0,0,12*len(ctl.layer_paths),12*len(ctl.layer_paths)])
                self.assertEqual(result['remote_to_idle'],24*len(ctl.layer_paths))
                self.assertEqual(sum(x['pairs'] for x in result['sampled_by_path'].values()),
                                 3*ctl.topk*len(ctl.layer_paths))
                bad=deepcopy(reports)
                bad[0]['stream'][0]['last_business']+=1
                with self.assertRaises(ValueError):
                    review.last_read(reports,joined,bad,**args)

    def test_routing_layers_with_no_detail_and_mismatched_axis(self):
        from tools.service_validation import ep_route_review as review
        self.configure(binding.ROUTE_NAMES,route_call.RouteLayers)
        name=binding.ROUTE_NAMES[0]
        with patch.dict(os.environ,DCAT_EP_DETAIL=''):
            ctl,raw,joined=self.cycle(name)
        reports=[row['report'] for row in joined]
        self.assertTrue(all(not r['records'] and r['steps']==2 and r['readers'] for r in reports))
        with self.assertRaisesRegex(ValueError,'EP_DETAIL_MISSING'):
            review._replay(reports,self.owners,ctl.layout,ctl.topk,reports[0]['epoch'],name,paths=ctl.layer_paths)
        ctl,raw,joined=self.cycle(name)
        first=raw[0]
        r=first['report']
        layers=decode_layers(r,first['rank'],ctl.layer_paths)
        self.assertEqual(len(layers),40)
        for field in ('layer','returned','active','schedule'):
            bad=deepcopy(layers)
            bad[-1][0][field]=None
            with self.assertRaisesRegex(ValueError,'EP_ROUTE_LAYER_BATCH'):
                encode_layers(r['epoch'],first['rank'],ctl.layer_paths,bad)
        with self.assertRaisesRegex(ValueError,'EP_ROUTE_AXIS'):
            review._replay([o['report'] for o in joined],self.owners,ctl.layout,ctl.topk,r['epoch'],name)

    def test_route_branch_drift_preserves_the_underlying_call(self):
        self.configure(binding.ROUTE_NAMES,route_call.RouteLayers)
        inv=self.inv[0]
        for name in binding.ROUTE_NAMES:
            epoch=fingerprint([[self.owners.service,'owner',1,name],'ops',inv.placement.identity])
            self.visit(inv,name,epoch,invalid=True)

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

    def cycle(self,name,early=False,shared=False,declared=False,route_steps=2):
        controller=PairedControl.__new__(PairedControl)
        controller.members=self.owners.members
        controller.pair=('q4',2)
        routing=name in binding.ROUTE_NAMES
        controller.ep_layers=not routing
        controller.ep_routing=routing and not declared
        if declared:
            controller.route_names=frozenset(binding.ROUTE_NAMES)
            controller.combined=controller.ep_layers=True
        controller.route_axis=binding.ROUTE_AXIS if routing else None
        controller.ep_temporary=True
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
            r,origin=self.visit(inv,name,epoch,early,shared=shared,declared=declared,route_steps=route_steps)
            controller.held.append(dict(operation='ops',unmodified=origin,
                                        rank=inv.identity['rank'],boot=inv.identity['boot']))
            rows.append(dict(rank=inv.identity['rank'],boot=inv.identity['boot'],report=r))
        def check(held):
            return binding.prepared_shards(held,facts,self.owners.members,route_owners=self.owners,column_name=None if routing else name)
        self.assertTrue(check(controller.held))
        self.assertFalse(check(controller.held[:-1]))
        self.assertFalse(check(controller.held[::-1]))
        output=deepcopy(rows)
        controller.join_ep(output,'report')
        if routing:
            for item in output:
                rep=item['report']
                self.assertFalse(rep['first_failure'],rep['first_failure'])
                self.assertEqual(list(rep['by_path']),controller.layer_paths)
                self.assertEqual(rep['steps'],route_steps)
                self.assertEqual(rep['valid_tokens'],[3]*rep['replayed_steps'])
                self.assertEqual(rep['active_pairs'],6*route_steps*len(controller.layer_paths))
                self.assertFalse(rep['selection_change_proven'] or rep['final_effect_proven'])
            self.assertEqual(output[-1]['report']['remote_to_idle'],6*route_steps*len(controller.layer_paths))
            return controller,rows,output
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
