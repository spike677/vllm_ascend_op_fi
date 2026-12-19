"""DP2 startup, using real declared layer sets and CPU tensors with a narrow FFN."""
import asyncio
from copy import deepcopy
import json
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from dcatpfi_tools.service_discovery import projection_sites
from dcatpfi_tools.service_discovery_report import summarize, lines
from dcatpfi_tools.service_replicas import merge_views
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_projection_binding import BoundInventory
from test_discovery_report import startup, CAT, NAME, SHA
from test_projection_manifest import model_fixture, release


def attach(layer, profile, cfg, ep_size):
    packed = profile=='q4'
    count = cfg.num_experts if packed else cfg.n_routed_experts
    n = count//ep_size
    h, m = cfg.hidden_size, cfg.moe_intermediate_size
    obj = layer.mlp.experts.routed_experts
    obj.global_redundant_expert_num=0
    obj.moe_config=NS(num_experts=count,num_local_experts=n,tp_size=1,tp_rank=0,
                      dp_size=2,ep_size=ep_size,is_sequence_parallel=True)
    obj.ascend_expert_map=torch.full((count,),-1,dtype=torch.int32)
    obj.w13_weight=torch.empty(n,h,m//4 if packed else 2*m,dtype=torch.int32 if packed else torch.int8)
    obj.w2_weight=torch.empty(n,m,h//8 if packed else h,dtype=torch.int32 if packed else torch.int8)
    if packed:
        for side,width in [('w13',2*m),('w2',h)]:
            setattr(obj,side+'_weight_offset',torch.empty(n,width,1))
            setattr(obj,side+'_scale_bias',torch.empty(n,width))
        obj.w13_weight_scale=torch.empty(n,2*m,dtype=torch.int64)
        obj.w2_weight_scale=torch.empty(n,1,h,dtype=torch.int64)
    else:
        obj.w13_weight_scale=torch.empty(n,2*m,dtype=torch.bfloat16)
        obj.w13_weight_scale_fp32=torch.empty(n,2*m)
        obj.w2_weight_scale=torch.empty(n,h,dtype=torch.bfloat16)
    return obj


def capture(width, change=None):
    profile='v41' if width==8 else 'q4'
    view=asyncio.run(startup(width))
    runner,_,digest,spec=model_fixture(profile)
    cfg=runner.vllm_config.model_config.hf_text_config
    cfg.moe_intermediate_size=4
    layers=runner.model.language_model.model.layers
    experts=[attach(l,profile,cfg,2*width) for l in layers]
    def fmt(t):
        return 29 if t.dtype==torch.int32 and t.ndim==3 else 2
    with patch.dict(sys.modules,torch_npu=NS(get_npu_format=fmt)), \
            patch.object(torch.Tensor,'cpu',side_effect=AssertionError), \
            patch.object(torch.Tensor,'clone',side_effect=AssertionError):
        for identity,row in zip(view['identity'], view['sites'],strict=True):
            group=identity['replica']
            for obj in experts:
                c=obj.moe_config
                c.ep_rank=group['ep'].index(group['rank'])
                c.dp_rank=group['engine']
                n=c.num_local_experts
                obj.ascend_expert_map.fill_(-1)[c.ep_rank*n:(c.ep_rank+1)*n]=torch.arange(n)
            if change:
                change(experts,group)
            cache=BoundInventory(runner,identity,identity['boot'],digest,spec)
            worker=NS(model_runner=runner,_dcat_service_identity=identity,
                      _dcat_projection_cache=(cache,None),_dcat_projection_attention=(None,'CPU'))
            projection_sites(worker,[NAME],row)
    return json.loads(json.dumps(view))


class ExpertSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original=capture(8)

    def setUp(self):
        lookup=patch('fault_injection.b3.service_projection_plan.installed',return_value=release())
        lookup.start()
        self.addCleanup(lookup.stop)

    def read(self, view):
        data=summarize(view,CAT,SHA)
        report=data['expert_inventory']
        self.assertFalse(report['qualification_granted'] or report['control_enabled']
                         or report['consumption_proven'] or report['recovery_proven'])
        return report

    def test_group_order_and_layout(self):
        for width,tag in ((1,'packed_w4'),(2,'packed_w4'),(8,'stacked')):
            view=self.original if width==8 else capture(width)
            result=self.read(view)
            self.assertTrue(result['complete'],str(result)[:480])
            self.assertEqual(len(result['checked']),40)
            self.assertEqual({x['storage_form'] for x in result['checked']},{tag})
            self.assertIsNone(result['actual_dispatch'])
            group=view['identity'][0]['ep']
            fields=result['operands']
            self.assertTrue(fields['complete'])
            self.assertEqual(fields['logical_projections'],46080 if width==8 else 30720)
            self.assertEqual([w['rank'] for w in fields['by_owner']],group)
            for item in fields['by_owner']:
                self.assertEqual(item['weight_objects'],80)
                self.assertEqual(item['scale_objects'],120 if width==8 else 80)
                self.assertGreater(item['weight_bytes'],0)
                self.assertGreater(item['scale_bytes'],0)
            self.assertNotEqual(group,view['members'])
            self.assertEqual([x['rank'] for x in result['physical_slots']],group)
            self.assertEqual([i for r in result['physical_slots'] for i in r['physical_ids']],
                             list(range(384 if width==8 else 256)))
            self.assertIn('40/40 层','\n'.join(lines(summarize(view,CAT,SHA),True)))

    def test_bad_slot_or_dynamic_owner_confined_to_layer(self):
        def change(objs,g):
            if g['engine']==1:
                objs[5].dynamic_eplb=True
                objs[6].ascend_expert_map.fill_(-1)
                objs[7].moe_config.dp_rank=0
                objs[8].w2_weight_offset=objs[8].w2_weight_offset[:,:2]
                objs[9]._static_logical_to_local_slot={0:3}
        result=self.read(capture(2,change))
        self.assertEqual(set(result['unresolved']),set(map(str,range(5,10))))
        self.assertEqual(len(result['checked']),35)

    def test_snapshot_bytes_are_per_owner_not_per_logical_reference(self):
        from dcatpfi_tools.b3_public_names import service_public_names
        for view,n in ((capture(1),30720),(capture(2),30720),(self.original,46080)):
            r=summarize(view,service_public_names(),SHA)
            roles=r['routed_limits']
            self.assertEqual(set(roles),{'weight','weight_scale'})
            totals=r['expert_inventory']['operands']['by_owner']
            for mode,key in (('weight','weight_bytes'),('weight_scale','scale_bytes')):
                scope=roles[mode]
                self.assertTrue(scope['complete'],scope)
                self.assertEqual(scope['logical_projections'],n)
                self.assertEqual(scope['all_workers_bytes'],sum(t[key] for t in totals))
                self.assertEqual([t['rank'] for t in scope['workers']],r['ep'])
                self.assertFalse(scope['headroom_verified'] or scope['control_enabled'] or
                                 scope['recovery_proven'] or scope['write_authorized'])
                self.assertIsNone(scope['selected_strategy'])
            self.assertEqual(roles['weight']['gain'],6 if n==30720 else 96)
            self.assertIn('路由专家权重码','\n'.join(lines(r,False)))
            self.assertEqual(roles['weight_scale']['static_status'],'LIMIT_EXCEEDED')
            self.assertEqual(summarize(view,service_public_names(),SHA,row=9)['routed_limits'],{})

    def test_recovery_report_keeps_footprint_errors_local(self):
        from dcatpfi_tools.b3_public_names import service_public_names
        for key in ('allocations','largest','rank_excess','object_limit','oversized','resident_bytes'):
            view=deepcopy(self.original)
            data=view['sites'][-1]['projection_inventory']['expert_storage']['weight_scale']
            data[key]=data[key]+1
            report=summarize(view,service_public_names(),SHA)
            self.assertTrue(report['expert_inventory']['complete'])
            self.assertTrue(report['routed_limits']['weight']['complete'])
            suspect=report['routed_limits']['weight_scale']
            self.assertEqual(suspect['reason'],'EP_SNAPSHOT_EXTENT',key)
            self.assertIsNone(suspect['all_workers_bytes'])
            self.assertFalse(suspect['complete'])

    def test_equal_count_wrong_order(self):
        bad=deepcopy(self.original)
        item=bad['sites'][-1]['projection_inventory']['expert_slots']
        item['layers'][20]['physical_ids'].reverse()
        item['sha256']=fingerprint({k:v for k,v in item.items() if k!='sha256'})
        result=self.read(bad)
        self.assertFalse(result['complete'])
        self.assertEqual(result['unresolved'],{'20':[dict(rank=bad['members'][-1],reason='EP_OWNER_LOCATION')]})
        self.assertEqual(len(result['checked']),39)

    def test_missing_stale_and_incomplete_evidence(self):
        for key in ('rank','ep','boot','binding','layers','sha256','missing'):
            bad=deepcopy(self.original)
            part=bad['sites'][-1]['projection_inventory']
            data=part['expert_slots']
            if key=='missing':
                del part['expert_slots']
            elif key=='sha256':
                data['sha256']='0'*64
            else:
                if key=='layers':
                    data['layers'].pop()
                elif key=='ep':
                    data['ep'].reverse()
                else:
                    data[key]=bad['members'][0]
                data['sha256']=fingerprint({k:v for k,v in data.items() if k!='sha256'})
            result=self.read(bad)
            self.assertFalse(result['complete'])
            self.assertIn('reason',result)
            self.assertNotIn('physical_slots',result)

    def test_gap_in_operands_never_erases_valid_owner_proof(self):
        for reason in ('missing','size','drift'):
            view=deepcopy(self.original)
            packet=view['sites'][-1]['projection_inventory']['expert_slots']
            row=packet['layers'][5]
            if reason=='missing':
                del row['operands']
            elif reason=='size':
                row['operands']['w2']['weight_bytes']+=1
            else:
                for field,c in (('w13',2*row['intermediate']),('w2',row['hidden'])):
                    copy=row['operands'][field]
                    copy['fused']=True
                    copy['scale_bytes']+=8*row['slots']*c
                    copy['scale_objects']+=1
            packet['sha256']=fingerprint({k:v for k,v in packet.items() if k!='sha256'})
            result=self.read(view)
            self.assertTrue(result['complete'])
            proof=result['operands']
            self.assertFalse(proof['complete'])
            self.assertEqual(len(proof['layers']),39)
            self.assertEqual(set(proof['unresolved']),{'5'})
            self.assertEqual(proof['logical_projections'],39*384*3)
            self.assertIsNone(proof['actual_writes'])
            self.assertIsNone(proof['actual_consumption'])
            self.assertIn(dict(missing='EP_NO_FIELDS',size='EP_FIELD_SIZE',drift='EP_FIELD_LAYOUT_DRIFT')[reason],
                          proof['unresolved']['5'][0]['reason'])

    def test_shutdown_does_not_inherit_stale_placement(self):
        from dcatpfi_tools.service_replicas import capture_id
        from hashlib import sha256
        before=self.original
        after=deepcopy(before)
        after.update(phase='before_stop',operation=capture_id(after['frontend'],'before_stop'),
                     startup_sha256=sha256(json.dumps(before,sort_keys=True,ensure_ascii=False).encode()).hexdigest())
        self.assertTrue(merge_views([after],startup=[before])['expert_inventory']['complete'])
        item=after['sites'][-1]['projection_inventory']['expert_slots']
        item['layers'][2]['physical_ids'].reverse()
        item['sha256']=fingerprint({k:v for k,v in item.items() if k!='sha256'})
        result=merge_views([after],startup=[before])['expert_inventory']
        self.assertIn('PLACEMENT_DRIFT',result['reason'])

def owner_fixture(width,ordinal=0,*,view=None):
    """One API, narrow FFN, genuine manifest families and non-contiguous rank order."""
    profile='q4' if width!=8 else 'v41'
    if view is None:
        view=asyncio.run(startup(width))
    identity=view['identity'][ordinal]
    runner,_,digest,spec=model_fixture(profile)
    cfg=runner.vllm_config.model_config.hf_text_config
    cfg.moe_intermediate_size=4
    group=identity['replica']
    experts=[]
    for layer in runner.model.language_model.model.layers:
        obj=attach(layer,profile,cfg,2*width)
        experts.append(obj)
        conf=obj.moe_config
        conf.ep_rank=group['ep'].index(identity['rank'])
        conf.dp_rank=group['engine']
        n=conf.num_local_experts
        obj.ascend_expert_map.fill_(-1)[conf.ep_rank*n:(conf.ep_rank+1)*n]=torch.arange(n)
        for role in ('w13','w2'):
            getattr(obj,role+'_weight').fill_(7)
            scale=getattr(obj,role+'_weight_scale')
            scale.fill_(1 if scale.dtype!=torch.int64 else 0x3f800000)
        if profile=='v41':
            obj.w13_weight_scale_fp32.fill_(1)
    boot=identity['boot']
    cache=BoundInventory(runner,identity,boot,digest,spec)
    item=next(r for r in view['sites'] if r['rank']==identity['rank'])
    worker=NS(model_runner=runner,_dcat_service_identity=identity,_dcat_projection_cache=(cache,None),
              _dcat_projection_attention=(None,'CPU'))
    projection_sites(worker,[NAME],item)
    return (cache,runner,identity,boot),item['projection_inventory']['expert_slots'],experts


class OwnerSurvey(unittest.TestCase):
    def test_approved_scope_vs_preflight_only(self):
        from fault_injection.b3.service_expert_domain import inspect_owner
        from fault_injection.b3.service_catalogue import CONTRACTS
        scale='b3.row21.weight_scale_corruption'
        code='b3.row2.weight_requant'
        def fmt(t):
            return 29 if t.dtype==torch.int32 and t.ndim==3 else 2
        with patch.dict(sys.modules,torch_npu=NS(get_npu_format=fmt)):
            for width in (1,2,8):
                args,facts,experts=owner_fixture(width,-1)
                def survey(name,layers):
                    return inspect_owner(*args,expected=facts,name=name,operation='txn',
                                         payload_limit=65536,layers=layers)
                result=survey(scale,[0,20,39])
                self.assertEqual(result['inventory'],facts['sha256'])
                self.assertEqual(result['gain'],CONTRACTS[scale].gain)
                self.assertEqual([r['layer'] for r in result['records']],[0,20,39])
                self.assertFalse(result['all_expert_layers'] or result['write_authorized'])
                for record in result['records']:
                    self.assertEqual(record['physical_ids'],facts['layers'][record['layer']]['physical_ids'])
                    self.assertTrue(all(v['before']!=v['target'] for f in record['fields'].values()
                                        for v in f.values()))
                if width==8:
                    result=survey(code,None)
                    self.assertEqual(len(result['records']),40)
                    self.assertTrue(result['all_expert_layers'])
                    self.assertTrue(all(v['changed']==v['nbytes'] for r in result['records']
                                        for f in r['fields'].values() for v in f.values()))
                else:
                    with self.assertRaisesRegex(ValueError,'W4_SEPARATE_CONTRACT'):
                        survey(code,None)
                for layers in ([],[0,0],[40],[True],[1,0]):
                    with self.assertRaisesRegex(ValueError,'EP_SELECTION'):
                        survey(scale,layers)
                # Inference-mode buffers have no version counter. Catch a map
                # change even when the pointer and the number of slots match.
                experts[-1].ascend_expert_map.data.fill_(-1)
                with patch.object(torch.Tensor,'cpu',side_effect=AssertionError):
                    with self.assertRaisesRegex(ValueError,'EP_OWNER_EMPTY_SLOT'):
                        survey(scale,None)
                facts['binding']='other'
                with self.assertRaisesRegex(ValueError,'EP_STALE_INVENTORY'):
                    survey(scale,[20])
                args[0].invalidate()
                with self.assertRaisesRegex(ValueError,'REVOKED'):
                    survey(scale,[20])

    def test_two_engines_reject_a_single_incomplete_owner(self):
        from dcatpfi_tools.service_replica_target import expert_proposals
        from fault_injection.b3.service_expert_domain import inspect_owner
        def fmt(t):
            return 29 if t.dtype==torch.int32 and t.ndim==3 else 2
        with patch.dict(sys.modules,torch_npu=NS(get_npu_format=fmt)), \
                patch('fault_injection.b3.service_projection_plan.installed',return_value=release()):
            for width in (2,8):
                view=asyncio.run(startup(width))
                name='b3.row21.weight_scale_corruption'
                scale=[]
                weight=[]
                local=[0,20,39]
                req=dict(operation='maintenance',payload_limit=65536)
                for i in range(len(view['identity'])):
                    args,facts,_=owner_fixture(width,i,view=view)
                    scale.append(inspect_owner(*args,expected=facts,name=name,layers=local,**req))
                    if width==8:
                        weight.append(inspect_owner(*args,expected=facts,name=NAME,**req))
                    args[0].invalidate()
                census=merge_views([view])
                def merge(values, op=name, layers=local):
                    return expert_proposals(census,view['identity'],view['sites'],values,
                                            operation=req['operation'],name=op,layers=layers)
                proof=merge(scale)
                self.assertEqual([r['rank'] for r in proof['by_rank']],view['members'])
                self.assertEqual(proof['logical_projections'],3*3*(384 if width==8 else 256))
                self.assertFalse(proof['write_authorized'] or proof['recovery_proven'])
                if weight:
                    all_weight=merge(weight,NAME,None)
                    self.assertEqual(all_weight['logical_projections'],46080)
                    self.assertTrue(all(x['changed_codes']==x['bytes'] for x in all_weight['by_rank']))
                with self.assertRaisesRegex(ValueError,'EP_PROPOSALS'):
                    merge(scale[:-1])
                with self.assertRaisesRegex(ValueError,'EP_PROPOSAL_IDENTITY'):
                    merge(scale[::-1])
                for case in ('rank','scope','operation','list','keys','digest','amount'):
                    bad=deepcopy(scale)
                    last=bad[-1]
                    row=last['records'][-1]
                    fields=row['fields']['w13']
                    key=next(iter(fields))
                    if case=='rank':
                        last['rank']=bad[0]['rank']
                    elif case=='scope':
                        last['all_expert_layers']=True
                    elif case=='operation':
                        last['operation']='old'
                    elif case=='list':
                        row['physical_ids'].reverse()
                    elif case=='keys':
                        fields['other']=fields.pop(key)
                    elif case=='digest':
                        fields[key]['target']=fields[key]['before']
                    elif case=='amount':
                        fields[key]['nbytes']+=8
                    last['sha256']=fingerprint({k:v for k,v in last.items() if k!='sha256'})
                    with self.assertRaisesRegex(ValueError,'EP_PROPOSAL',msg=case):
                        merge(bad)

class ColdScalePreflight(unittest.TestCase):
    def test_preflight_is_explicit_one_api_without_mutation_methods(self):
        import os
        from dcatpfi_tools import service_discovery as d
        from dcatpfi_tools.service_ep_scale_preflight import MODE, ScaleWorker
        args=NS(worker_extension_cls=ScaleWorker.__module__+'.ScaleWorker',
                middleware=['business.Existing',d.MIDDLEWARE],data_parallel_size=2,
                tensor_parallel_size=1,enable_expert_parallel=True,enforce_eager=True,
                pipeline_parallel_size=1,api_server_count=1,host='127.0.0.1',port=19729)
        with patch.dict(os.environ,DCAT_DISCOVERY_EP=MODE,DCAT_DISCOVERY_SCOPE='catalogue',
                        DCAT_DISCOVERY_FINAL='before_stop',DCAT_DISCOVERY_DIR='/evidence',
                        DCAT_SERVICE_PROFILE='q4'):
            d.validate(args)
            from dcatpfi_tools.service_replicas import ReplicaDiscovery
            from test_service_replicas import MockCore
            normalized=NS(**{**vars(args),'api_server_count':None})
            with self.assertRaisesRegex(ValueError,'EP_SCALE_SCOPE'):
                d.validate(normalized)
            with patch.dict(os.environ,DCAT_DISCOVERY_RUN_ID='c'*32):
                client=MockCore(1)
                front=ReplicaDiscovery(client,normalized).front
                d.validate(normalized,front=front)
                d.validate(args,front=front)
                for key,value in [('api_count',2),('api_index',1),('lb','hybrid'),('engines',[0]),
                                  ('engines',[0,0]),('api_count',True),('width',2),('port',19721)]:
                    with self.assertRaisesRegex(ValueError,'EP_SCALE_CLIENT'):
                        d.validate(normalized,front=dict(front,**{key:value}))
                client.client_count=2
                with self.assertRaisesRegex(ValueError,'EP_SCALE_CLIENT'):
                    d.validate(normalized,front=ReplicaDiscovery(client,normalized).front)
                self.assertFalse(client.log)
            self.assertEqual([k for k in vars(ScaleWorker) if k.startswith('dcat')],['dcat_service'])
            with self.assertRaisesRegex(ValueError,'OPERATION'):
                ScaleWorker.dcat_service(NS(),'applied',{})
            for key,val in [('api_server_count',2),('api_server_count',True),('host','0.0.0.0'),
                            ('worker_extension_cls',d.WORKER),('tensor_parallel_size',2)]:
                with self.assertRaises(ValueError):
                    d.validate(NS(**{**vars(args),key:val}))
            os.environ.pop('DCAT_DISCOVERY_EP')
            with self.assertRaises(ValueError):
                d.validate(args)

    def test_complete_live_domains_no_replay_or_mixing(self):
        import os,hashlib
        from dcatpfi_tools.service_ep_scale_preflight import sample,operation,reconcile
        view=asyncio.run(startup(1))
        view['frontend']['port']=19729
        run=view['frontend']['run']
        view['operation']=operation(run,'startup')
        def fmt(t):
            return 29 if t.dtype==torch.int32 and t.ndim==3 else 2
        from unittest.mock import Mock
        sync=Mock()
        with patch.dict(os.environ,DCAT_DISCOVERY_RUN_ID=run), \
             patch.dict(sys.modules,torch_npu=NS(get_npu_format=fmt)), \
             patch.object(torch,'npu',NS(synchronize=sync),create=True), \
             patch('fault_injection.b3.service_projection_plan.installed',return_value=release()):
            workers=[]
            for i,r in enumerate(view['sites']):
                (cache,runner,x,_),_,layers=owner_fixture(1,i,view=view)
                w=NS(model_runner=runner,_dcat_service_identity=x,_dcat_projection_cache=(cache,None))
                workers.append(w)
                r['expert_scales']=sample(w,r,'startup')
                self.assertTrue(all(torch.all(layer.w2_weight_scale==0x3f800000) for layer in layers))
            first=merge_views([view])
            p=reconcile(first,view)
            self.assertEqual(p['logical_projections'],30720)
            self.assertFalse(p['actual_writes'] or p['write_authorized'] or p['matched_after_workload'])
            after=deepcopy(view)
            after.update(phase='before_stop',operation=operation(run,'before_stop'),
                         startup_sha256=hashlib.sha256(json.dumps(view,sort_keys=True,
                                                        ensure_ascii=False).encode()).hexdigest())
            census=merge_views([after],startup=[view])
            with self.assertRaisesRegex(ValueError,'EP_PROPOSAL_IDENTITY'):
                reconcile(census,after,startup=view)
            for i,r in enumerate(after['sites']):
                r['expert_scales']=sample(workers[i],r,'before_stop')
            self.assertTrue(reconcile(census,after,startup=view)['matched_after_workload'])
            self.assertEqual(sync.call_count,8)
            last=after['sites'][-1]['expert_scales']
            last['records'][-1]['fields']['w2']['w2_weight_scale']['before']='a'*64
            last['sha256']=fingerprint({k:v for k,v in last.items() if k!='sha256'})
            with self.assertRaisesRegex(ValueError,'EP_SCALE_DRIFT'):
                reconcile(census,after,startup=view)
            workers[0].model_runner.execute_model_state=object()
            with self.assertRaisesRegex(ValueError,'EP_SCALE_WORKER'):
                sample(workers[0],after['sites'][0],'before_stop')

class PackedCodeProposal(unittest.TestCase):
    def test_routed_codes_count_lanes_and_require_the_declared_encoding(self):
        from dcatpfi_tools.service_replica_target import expert_proposals
        from fault_injection.b3.service_catalogue import CONTRACTS
        from fault_injection.b3.service_expert_domain import W4_CODE, inspect_owner, proposal_spec
        self.assertNotIn(W4_CODE,CONTRACTS)
        contract,bits=proposal_spec(W4_CODE,'W4A8_DYNAMIC')
        self.assertEqual((contract.gain,bits),(6,4))
        with self.assertRaisesRegex(ValueError,'EP_NOT_PACKED_W4'):
            proposal_spec(W4_CODE,'W8A8_DYNAMIC')
        with self.assertRaisesRegex(ValueError,'EP_W4_SEPARATE_CONTRACT'):
            proposal_spec(NAME,'W4A8_DYNAMIC')
        def fmt(t):
            return 29 if t.dtype==torch.int32 and t.ndim==3 else 2
        with patch.dict(sys.modules,torch_npu=NS(get_npu_format=fmt)), \
                patch('fault_injection.b3.service_projection_plan.installed',return_value=release()):
            for width in (1,2):
                view=asyncio.run(startup(width))
                group=[]
                layers=[0,39]
                for i in range(len(view['identity'])):
                    args,facts,experts=owner_fixture(width,i,view=view)
                    report=inspect_owner(*args,expected=facts,name=W4_CODE,layers=layers,
                                         payload_limit=65536,operation='code')
                    # Each int32 is 0x00000007. Only the low nibble is saturated.
                    for record in report['records']:
                        for fields in record['fields'].values():
                            value,=fields.values()
                            size=value['nbytes']
                            self.assertEqual((value['bits'],value['eligible'],value['changed']),
                                             (4,2*size,7*size//4))
                            import hashlib
                            self.assertEqual(value['target'], hashlib.sha256(
                                bytes.fromhex('67666666')*(size//4)).hexdigest())
                    group.append(report)
                    self.assertTrue(torch.all(experts[0].w13_weight==7).item())
                    args[0].invalidate()
                census=merge_views([view])
                def join(values):
                    return expert_proposals(census,view['identity'],view['sites'],values,
                                            operation='code',name=W4_CODE,layers=layers)
                facts=join(group)
                self.assertEqual(facts['logical_projections'],256*3*len(layers))
                self.assertFalse(facts['write_authorized'] or facts['recovery_proven'])
                for r in facts['by_rank']:
                    self.assertEqual(r['eligible_codes'],r['bytes']*2)
                    self.assertEqual(r['changed_codes'],7*r['bytes']//4)
                for attr,wrong in (('eligible',1),('changed',1<<40),('gain',96),('bits',8),('bits',4.0)):
                    damaged=deepcopy(group)
                    party=damaged[-1]
                    party['records'][1]['fields']['w2']['w2_weight'][attr]=wrong
                    party['sha256']=fingerprint({k:v for k,v in party.items() if k!='sha256'})
                    with self.assertRaisesRegex(ValueError,'EP_PROPOSAL_CODE'):
                        join(damaged)

class ExpertScaleReview(unittest.TestCase):
    def setUp(self):
        def fmt(t):
            return 29 if t.dtype==torch.int32 and t.ndim==3 else 2
        self.enterContext(patch.dict(sys.modules,torch_npu=NS(get_npu_format=fmt)))
        self.enterContext(patch('fault_injection.b3.service_projection_plan.installed',return_value=release()))

    def fixture(self,width,layers,*,name=None,alter=None):
        from dcatpfi_tools.service_replica_target import ExpertWriteGroup
        from fault_injection.b3.service_expert_scale_write import SCALE_NAME, OwnerWrites
        from fault_injection.b3.service_expert_domain import inspect_owner
        view=asyncio.run(startup(width))
        name=name or SCALE_NAME
        req=dict(operation='ops-a',payload_limit=65536,layers=layers)
        parts=[]
        for i in range(2*width):
            args,facts,objs=owner_fixture(width,i,view=view)
            if alter:
                alter(i,objs)
            report=inspect_owner(*args,expected=facts,name=name,**req)
            parts.append((args,facts,objs,report))
        census=merge_views([view])
        proposals=[p[-1] for p in parts]
        def review(reports):
            return ExpertWriteGroup.review(census,view['identity'],view['sites'],reports,
                                           operation=req['operation'],layers=layers,name=name)
        with self.assertRaisesRegex(ValueError,'EP_PROPOSALS'):
            review(proposals[:-1])
        with self.assertRaisesRegex(ValueError,'EP_PROPOSAL_IDENTITY'):
            review(proposals[::-1])
        group=review(proposals)
        with self.assertRaisesRegex(ValueError,'EP_SCALE_MEMBER'):
            group.check(view['identity'][0],'ops-a',proposals[-1]['sha256'])
        with self.assertRaisesRegex(ValueError,'EP_SCALE_MEMBER'):
            group.check(dict(view['identity'][0],boot='new'),'ops-a',proposals[0]['sha256'])
        owners=[OwnerWrites(*a,expected=e,proposal=p,group=group,name=name,**req) for a,e,_,p in parts]
        return group,owners,[p[2] for p in parts]

    def run_group(self,width,layers):
        group,owners,objs=self.fixture(width,layers)
        ready=[w.precommit() for w in owners]
        self.assertFalse(group.reconcile(ready,phase='ready')['write_authorized'])
        applied=[w.install(ready) for w in owners]
        proof=group.reconcile(applied,phase='applied')
        self.assertEqual(proof['logical_projections'],(384 if width==8 else 256)*3*(len(layers) if layers else 40))
        self.assertFalse(proof['recovery_proven'])
        self.assertTrue(proof['recovery_required'])
        for w,fields in zip(owners,objs,strict=True):
            self.assertTrue(all(torch.all(l.w13_weight==7) for l in fields))
            if layers:
                self.assertTrue(torch.all(fields[1].w2_weight_scale==(1 if width==8 else 0x3f800000)))
            with self.assertRaisesRegex(ValueError,'EP_SCALE_OWNER_STATE'):
                w.install(ready)
        for responses in (applied[:-1],applied[::-1],applied[:-1]+[ready[-1]]):
            with self.assertRaisesRegex(ValueError,'EP_SCALE_'):
                group.reconcile(responses,phase='applied')
        bad=deepcopy(applied)
        bad[-1]['layers'][-1]['bytes_verified']-=1
        bad[-1]['layers'][0]['bytes_verified']+=1
        with self.assertRaisesRegex(ValueError,'EP_SCALE_GROUP_EXTENT'):
            group.reconcile(bad,phase='applied')

    def test_both_code_widths_preserve_scales_and_non_target_layers(self):
        from fault_injection.b3.service_expert_domain import W4_CODE
        def run(width,name,layers,expected):
            group,owners,objs=self.fixture(width,layers,name=name)
            ready=[w.precommit() for w in owners]
            self.assertFalse(group.reconcile(ready,phase='ready')['write_authorized'])
            proofs=[w.install(ready) for w in owners]
            merged=group.reconcile(proofs,phase='applied')
            self.assertEqual(merged['logical_projections'],3*(256 if width!=8 else 384)
                             *(len(layers) if layers else 40))
            self.assertTrue(merged['actual_copies']>0 and merged['recovery_required'])
            for fields in objs:
                for n,layer in enumerate(fields):
                    for key in ('w13','w2'):
                        value=expected if layers is None or n in layers else 7
                        self.assertTrue(torch.all(getattr(layer,key+'_weight')==value))
                        self.assertTrue(torch.all(getattr(layer,key+'_weight_scale')==
                                                  (1 if width==8 else 0x3f800000)))
                    if width==8:
                        self.assertTrue(torch.all(layer.w13_weight_scale_fp32==1))
            proofs[-1]['layers'][-1]['changed_codes']-=1
            with self.assertRaisesRegex(ValueError,'EP_SCALE_GROUP_EXTENT'):
                group.reconcile(proofs,phase='applied')
        run(1,W4_CODE,None,0x66666667)
        run(2,W4_CODE,[0,39],0x66666667)
        run(8,NAME,[0,20,39],103)

    def test_saturated_owner_is_still_present_and_observed(self):
        from fault_injection.b3.service_expert_domain import W4_CODE
        def saturate(i,objs):
            if i==1:
                for key in ('w13_weight','w2_weight'):
                    getattr(objs[0],key).data.fill_(0x77777777)
        group,owners,_=self.fixture(1,[0],name=W4_CODE,alter=saturate)
        ready=[w.precommit() for w in owners]
        reports=[w.install(ready) for w in owners]
        self.assertTrue(group.reconcile(reports,phase='applied')['recovery_required'])
        self.assertTrue(reports[0]['copies'])
        self.assertFalse(reports[1]['copies'] or reports[1]['recovery_required'])
        self.assertTrue(reports[1]['layers'][0]['unchanged_blocks']>0)
        reports[-1]['layers'][0]['unchanged_blocks']-=1
        with self.assertRaisesRegex(ValueError,'EP_SCALE_GROUP_EXTENT'):
            group.reconcile(reports,phase='applied')

    def test_code_transfer_failure_and_late_source_change(self):
        from fault_injection.b3.service_expert_domain import W4_CODE
        from fault_injection.b3.service_expert_code_write import _WeightBlocks
        group,owners,objs=self.fixture(1,[0,39],name=W4_CODE)
        ready=[w.precommit() for w in owners]
        first,last=owners
        objs[0][-1].w2_weight_scale.data.fill_(0)
        with self.assertRaisesRegex(ValueError,'EP_SCALE_PROTECTED'):
            first.install(ready)
        self.assertEqual(first.status()['attempted'],0)
        transfer=_WeightBlocks.write
        def lose_ack(writer,at,source,target):
            transfer(writer,at,source,target)
            if at==65536:
                raise RuntimeError('TRANSFER_INTERRUPTED')
        with patch.object(_WeightBlocks,'write',lose_ack):
            with self.assertRaisesRegex(RuntimeError,'TRANSFER_INTERRUPTED'):
                last.install(ready)
        self.assertEqual((last.phase,last.status()['attempted'],last.status()['copies']),('uncertain',2,1))
        self.assertTrue(last.status()['recovery_required'])
        with self.assertRaisesRegex(ValueError,'EP_SCALE_OWNER_STATE'):
            last.install(ready)
        with self.assertRaisesRegex(ValueError,'EP_SCALE_RECEIPT'):
            group.reconcile([w.status() for w in owners],phase='applied')

    def test_both_engines_all_expert_layers(self):
        self.run_group(1,None)

    def test_two_and_eight_shards_local_selection(self):
        self.run_group(2,[0,20,39])
        self.run_group(8,[0,20,39])

    def test_late_placement_and_content_change_block_all_writes(self):
        with torch.inference_mode():
            _,owners,objs=self.fixture(1,[0,39])
            ready=[w.precommit() for w in owners]
            objs[-1][-1].ascend_expert_map.fill_(-1)
            objs[0][-1].w2_weight_scale[0,0,0]+=1
            for w,fields in zip(owners,objs,strict=True):
                with self.assertRaisesRegex(ValueError,'EP_SCALE_(STALE|PLACEMENT)'):
                    w.install(ready)
                self.assertEqual((w.status()['attempted'],w.phase),(0,'rejected'))
                self.assertTrue(torch.all(fields[0].w13_weight_scale==0x3f800000))

    def test_uncertain_tail_is_not_an_idle_owner(self):
        group,owners,_=self.fixture(1,[0,39])
        ready=[w.precommit() for w in owners]
        group.reconcile(ready,phase='ready')
        first,last=owners
        with patch.object(last.work[-1],'install',side_effect=RuntimeError('LOST_ACK')):
            with self.assertRaisesRegex(RuntimeError,'LOST_ACK'):
                last.install(ready)
        self.assertEqual((last.phase,last.status()['recovery_required']),('uncertain',True))
        with self.assertRaisesRegex(ValueError,'EP_SCALE_OWNER_STATE'):
            last.install(ready)
        with self.assertRaisesRegex(ValueError,'EP_SCALE_RECEIPT'):
            group.reconcile([first.status(),last.status()],phase='ready')


    def test_all_members_required_before_a_single_copy(self):
        from fault_injection.b3.service_expert_domain import W4_CODE
        group,owners,objs=self.fixture(1,[0],name=W4_CODE)
        ready=[w.precommit() for w in owners]
        with self.assertRaisesRegex(ValueError,'EP_SCALE_GROUP'):
            owners[0].install(ready[:1])
        with self.assertRaisesRegex(ValueError,'EP_SCALE_RECEIPT'):
            owners[1].install([ready[1],ready[1]])
        self.assertTrue(all(not o.status()['attempted'] for o in owners))
        self.assertTrue(all(torch.all(layers[0].w13_weight==7) for layers in objs))

    def test_local_status_cannot_replace_preparation_or_be_replayed(self):
        group,owners,_=self.fixture(1,[0])
        with self.assertRaisesRegex(ValueError,'EP_SCALE_RECEIPT'):
            group.reconcile([w.status() for w in owners],phase='ready')
        ready=[w.precommit() for w in owners]
        ready[0]['prepared']='b'*64
        with self.assertRaisesRegex(ValueError,'EP_WRITE_STALE_PREPARATION'):
            owners[0].install(ready)
        self.assertEqual(owners[0].status()['attempted'],0)
        with self.assertRaisesRegex(ValueError,'EP_SCALE_OWNER_STATE'):
            owners[0].precommit()

    def test_disjoint_preparation_rounds_cannot_form_an_applied_group(self):
        group,owners,_=self.fixture(1,[0])
        ready=[w.precommit() for w in owners]
        one=owners[0].install(ready)
        # Simulate different receipts issued to the second rank.
        different=deepcopy(ready)
        different[0]['prepared']='d'*64
        two=owners[1].install(different)
        self.assertNotEqual(one['ballot'],two['ballot'])
        with self.assertRaisesRegex(ValueError,'EP_SCALE_RECEIPT'):
            group.reconcile([one,two],phase='applied')
        self.assertTrue(all(o.status()['recovery_required'] for o in owners))

class ColdCodePreflight(unittest.TestCase):
    def test_only_pinned_code_window_not_scale_or_default(self):
        import os
        from dcatpfi_tools import service_discovery as d
        from dcatpfi_tools.service_ep_code_preflight import MODE, CodeWorker, STAGE
        args=NS(worker_extension_cls=CodeWorker.__module__+'.CodeWorker',
                middleware=['business.Existing',d.MIDDLEWARE],data_parallel_size=2,
                tensor_parallel_size=1,enable_expert_parallel=True,enforce_eager=True,
                pipeline_parallel_size=1,api_server_count=1,host='127.0.0.1',port=19729)
        with patch.dict(os.environ,DCAT_DISCOVERY_EP=MODE,DCAT_DISCOVERY_SCOPE='catalogue',
                        DCAT_DISCOVERY_FINAL='before_stop',DCAT_DISCOVERY_DIR='/evidence',
                        DCAT_SERVICE_PROFILE='q4',DCAT_DISCOVERY_RUN_ID='1'*32):
            d.validate(args)
            with self.assertRaisesRegex(ValueError,'OPERATION'):
                CodeWorker.dcat_service(NS(),'applied',{})
            with self.assertRaisesRegex(ValueError,'CODE_PACKET'):
                CodeWorker.dcat_service(NS(),STAGE,dict(boots={},index=0,operation='unknown'))
            for flag in ('q4-ep-scale-preflight','q4-dp2-tp1-ep2','unknown'):
                os.environ['DCAT_DISCOVERY_EP']=flag
                with self.assertRaises(ValueError):
                    d.validate(args)

    def test_all_layers_then_digest_only_no_parameter_write(self):
        import os,hashlib
        from dcatpfi_tools import service_ep_code_preflight as pc
        from unittest.mock import Mock
        view=asyncio.run(startup(1))
        view['frontend']['port']=19729
        run=view['frontend']['run']
        view['operation']=pc.operation(run,'startup')
        def fmt(t):
            return 29 if t.dtype==torch.int32 and t.ndim==3 else 2
        self.enterContext(patch.dict(os.environ,DCAT_DISCOVERY_RUN_ID=run,DCAT_DISCOVERY_EP=pc.MODE,
                                     DCAT_DISCOVERY_SCOPE='catalogue',DCAT_DISCOVERY_FINAL='before_stop',
                                     DCAT_DISCOVERY_DIR='/evidence'))
        self.enterContext(patch.dict(sys.modules,torch_npu=NS(get_npu_format=fmt)))
        self.enterContext(patch.object(torch,'npu',NS(synchronize=Mock()),create=True))
        self.enterContext(patch('fault_injection.b3.service_projection_plan.installed',return_value=release()))
        workers=[]
        boots={str(x['rank']):x['boot'] for x in view['identity']}
        for i,r in enumerate(view['sites']):
            (cache,runner,x,_),facts,layers=owner_fixture(1,i,view=view)
            w=NS(model_runner=runner,_dcat_service_identity=x,_dcat_projection_cache=(cache,None),
                 _dcat_code_cursor=0,_dcat_code_slots=facts)
            workers.append(w)
        # The underlying vLLM world API has separate identity tests. Use these
        # measured local group fields for its status replies here.
        def status(w,stage,data):
            self.assertEqual((stage,data),('status',dict(boots=boots)))
            ident=w._dcat_service_identity
            return dict(binding=None,report=dict(idle=True,pins=0),trace=None,boot=ident['boot'],
                        engine=ident['replica']['engine'],rank=ident['rank'],run=run)
        self.enterContext(patch.object(pc.ReadOnlyWorker,'dcat_service',status))
        async def collect(stage,data):
            received={}
            for w in workers:
                item=pc.CodeWorker.dcat_service(w,stage,data)
                received[item['engine']]=[item]
            return received
        controller=NS(front=view['frontend'],groups=[[x['rank']] for x in view['identity']],
                      boots=boots,_collect=collect)
        with patch.object(torch.Tensor,'copy_',side_effect=AssertionError('mutation')):
            asyncio.run(pc.collect(controller,view['sites']))
        first=pc.reconcile(merge_views([view]),view)
        self.assertEqual((first['packets'],first['logical_projections']),(20,30720))
        self.assertTrue(all(r['objects']==80 and r['eligible_codes']==r['bytes']*2
                            and 8*r['changed_codes']==7*r['eligible_codes'] for r in first['by_rank']))
        self.assertFalse(first['write_authorized'] or first['actual_writes'] or first['matched_after_workload'])
        with self.assertRaisesRegex(ValueError,'EP_CODE_DUPLICATE'):
            asyncio.run(collect(pc.STAGE,dict(boots=boots,index=20,operation=view['operation'])))
        after=deepcopy(view)
        after.update(phase='before_stop',operation=pc.operation(run,'before_stop'),
                     startup_sha256=hashlib.sha256(json.dumps(view,sort_keys=True,
                                                            ensure_ascii=False).encode()).hexdigest())
        for w,r in zip(workers,after['sites'],strict=True):
            del r['expert_codes']
            r['expert_code_readback']=pc.originals(pc._context(w,r),w._dcat_code_slots)
        joined=merge_views([after],startup=[view])
        self.assertTrue(pc.reconcile(joined,after,startup=view)['matched_after_workload'])
        after['sites'][1]['expert_code_readback'].pop()
        with self.assertRaisesRegex(ValueError,'EP_CODE_DRIFT'):
            pc.reconcile(joined,after,startup=view)
        view['sites'][0]['expert_codes'].reverse()
        with self.assertRaisesRegex(ValueError,'EP_PROPOSAL_IDENTITY'):
            pc.reconcile(merge_views([view]),view)
