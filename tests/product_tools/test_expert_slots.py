"""DP2 startup, using real declared layer sets and CPU tensors with a narrow FFN."""
import asyncio
from copy import deepcopy
import json
import sys
from types import SimpleNamespace as NS, FunctionType, ModuleType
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
                c.sp_size=width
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

    def test_service_and_expert_parallel_groups_are_independent(self):
        for width in (2,8):
            view=self.original if width==8 else capture(width)
            r=self.read(view)
            self.assertEqual(tuple(r['ordered_tp'][0]+r['ordered_tp'][1]),tuple(view['members']))
            self.assertTrue(all(x['routing_layout_verified'] and x['sp_size']==width
                                for x in r['checked']))
            for change in ('ep_rank','expert_tp','source_dp','service_tp','sp_size','missing'):
                bad=deepcopy(view)
                data=bad['sites'][-1]['projection_inventory']['expert_slots']
                layer=data['layers'][20]
                mapping=layer['topology']
                if change=='missing':
                    del layer['topology']
                elif change in ('source_dp','service_tp'):
                    mapping[change].reverse()
                elif change=='ep_rank':
                    mapping[change]=(mapping[change]+1)%(2*width)
                elif change=='sp_size':
                    mapping[change]=1
                else:
                    mapping[change]=width
                data['sha256']=fingerprint({k:v for k,v in data.items() if k!='sha256'})
                out=self.read(bad)
                if change in ('sp_size','missing'):
                    self.assertTrue(out['complete'])
                    self.assertFalse(out['checked'][20]['routing_layout_verified'])
                else:
                    self.assertEqual(list(out['unresolved']),['20'])
                    self.assertEqual(out['unresolved']['20'][0]['reason'],'EP_LAYER_TOPOLOGY')
                self.assertIsNone(out['actual_dispatch'])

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

_BASE='vllm.v1.worker.gpu.model_runner'
_ASCEND='vllm_ascend.worker.v2.model_runner'
_PARALLEL='vllm.distributed.parallel_state'


class GPUModelRunner(NS):
    __module__=_BASE

    def execute_model(self,scheduler_output,intermediate_tensors=None,
                      dummy_run=False,is_profile=False):
        input_batch=self.prepare_inputs(scheduler_output,None,None,0)
        return self.execute_cpu(scheduler_output,dummy_run,is_profile)

    # frame_for reads the actual function's module globals and local input_batch.
    execute_model=FunctionType(execute_model.__code__,{'__name__':_BASE},
                               argdefs=execute_model.__defaults__)


class NPUModelRunner(GPUModelRunner):
    __module__=_ASCEND

    def execute_model(self,scheduler_output,intermediate_tensors=None,
                      dummy_run=False,is_profile=False):
        return super().execute_model(scheduler_output,intermediate_tensors,dummy_run,is_profile)
    execute_model.__module__=_ASCEND

    def prepare_inputs(self,scheduler_output,batch_req_state,batch_desc,num_active_loras):
        if not hasattr(self,'prepare_cpu'):
            raise AssertionError('selection request')
        return self.prepare_cpu(scheduler_output)
    prepare_inputs.__module__=_ASCEND


class GroupCoordinator(NS):
    __module__=_PARALLEL

    def __init__(self,identity,axis):
        members=list(identity['replica'][axis])
        rank=identity['rank']
        super().__init__(rank=rank,ranks=members,world_size=len(members),
                         rank_in_group=members.index(rank))

    def all_gather(self,input_,dim=-1):
        return self.gather(input_,dim)

    def reduce_scatter(self,input_,dim=-1):
        return self.scatter(input_,dim)


def reader_modules(identity,dp,tp=None):
    modules={k:ModuleType(k) for k in (_PARALLEL,_ASCEND,_BASE)}
    modules[_ASCEND].NPUModelRunner=NPUModelRunner
    modules[_BASE].GPUModelRunner=GPUModelRunner
    for key in (_ASCEND,_BASE):
        parent=key.rsplit('.',1)[0]
        modules[parent]=ModuleType(parent)
        modules[parent].model_runner=modules[key]
    parallel=modules[_PARALLEL]
    parallel.GroupCoordinator=GroupCoordinator
    for axis,actual in (('world',None),('dp',dp),('ep',None),('tp',tp)):
        obj=actual if actual is not None else GroupCoordinator(identity,axis)
        setattr(parallel,'get_'+axis+'_group',lambda obj=obj:obj)
    return modules


def column_fixture(runner,identity,experts):
    """A non-SP V2 runner with the service TP separate from the routed experts."""
    from fault_injection.b3.service_admission import deployment
    class AscendW4A8DynamicFusedMoEMethod:
        use_expert_weight_list=False
        is_per_channel_weight=True
        def supports_fused_activation(self,activation):
            return activation=='silu'
        def apply_gmm1_act_quant(self):
            raise AssertionError('selection request')
        def apply_gmm2(self):
            raise AssertionError('selection request')
    r=NPUModelRunner(req_states=NS(req_id_to_index={}))
    r.model=runner.model
    r.batch_sharder=None
    c=r.vllm_config=runner.vllm_config
    c.parallel_config=NS(tensor_parallel_size=2,enable_expert_parallel=True,
                         pipeline_parallel_size=1,data_parallel_size=2)
    c.model_config.hf_config=NS(model_type='qwen4_exp',architectures=['Qwen4MoeForConditionalGeneration'])
    text=c.model_config.hf_text_config
    text.model_type='qwen4_exp_text'
    text.layer_types=['indexed_attention' if k=='full_attention' else k for k in text.layer_types]
    c.model_config.enforce_eager=True
    c.lora_config=c.kv_transfer_config=c.speculative_config=None
    c.cache_config=NS(enable_prefix_caching=True)
    c.scheduler_config=NS(async_scheduling=True,max_num_seqs=32,max_num_batched_tokens=4096)
    identity['runtime']=deployment(r)
    column=GroupCoordinator(identity,'dp')
    comm=NS(token_dispatcher=NS(top_k=8,num_experts_local=64))
    for i,(decoder,m) in enumerate(zip(r.model.language_model.model.layers,experts,strict=True)):
        decoder.layer_idx=i
        decoder.use_sequence_parallel=decoder.use_hc_sequence_parallel=False
        decoder.mlp.is_sequence_parallel=False
        decoder.mlp.gate=NS(weight=torch.empty(256,2048,device='meta'))
        m.comm=comm
        m.moe_config.dp_group=column
        m.moe_config.pcp_size=1
        m.router=NS(eplb_state=None)
        m.apply_router_weight_on_input=False
        m.activation='silu'
        m.quant_method.quant_method=AscendW4A8DynamicFusedMoEMethod()
    return r

def owner_fixture(width,ordinal=0,*,view=None,sp=True,initialize=None,columns=False):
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
        conf.is_sequence_parallel=sp
        conf.sp_size=width if sp else 1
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
    if initialize:
        initialize(ordinal,experts)
    if columns:
        runner=column_fixture(runner,identity,experts)
    elif width==1 and profile=='q4':
        runner=NPUModelRunner(**vars(runner))
        runner.req_states=NS(req_id_to_index={})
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

    def fixture(self,width,layers,*,name=None,alter=None,sp=True,restart=False,columns=False):
        from dcatpfi_tools.service_replica_target import ExpertWriteGroup
        from fault_injection.b3.service_expert_scale_write import SCALE_NAME, OwnerWrites
        from fault_injection.b3.service_expert_domain import inspect_owner
        view=asyncio.run(startup(width))
        name=name or SCALE_NAME
        req=dict(operation='ops-a',payload_limit=65536,layers=layers)
        parts=[]
        for i in range(2*width):
            args,facts,objs=owner_fixture(width,i,view=view,sp=sp,initialize=alter,columns=columns)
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
        if restart:
            from dcatpfi_tools.service_transition_evidence import Transition
            group=group.with_restart(Transition(group.service,3,'tester',tuple(x[0] for x in group.bindings),
                                               True,True,False,'enable'))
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
                    getattr(objs[0],key).fill_(0x77777777)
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


    @staticmethod
    def grouped_pair(owner, layer, module, *, mutate=None,sizes=None):
        from dcatpfi_tools.service_ep_scale import GatherReads
        from fault_injection.b3.service_projection_grouped import RoutedRows
        n,h,_=module.w13_weight.shape
        m=module.w2_weight.shape[1]
        count=torch.zeros(n,dtype=torch.int64)
        count[:2]=2
        total=4
        if sizes:
            count[:]=torch.tensor(sizes)
            total=2*int(count.sum())
        edge=GatherReads()
        edge.persistent=owner
        edge.spec=owner.by_layer[layer].spec
        edge.site=NS(layer=layer,module=module,hidden=h,local=m)
        edge.call={'rows':RoutedRows(count,count.clone(),(),(),0,total),
                   'packet':(torch.ones(total,h,dtype=torch.int8),torch.ones(total))}
        for role in ('w13','w2'):
            first=role=='w13'
            codes,scale=edge.call['packet']
            args=dict(group_list=count,group_list_type=1,weight=[getattr(module,role+'_weight')])
            if first:
                args.update(x=codes,x_scale=scale,dequant_mode=0,
                            weight_assist_matrix=[module.w13_scale_bias],weight_scale=[module.w13_weight_scale])
                result=(torch.zeros(total,m,dtype=torch.int8),torch.ones(total))
            else:
                args.update(x=[codes],per_token_scale=[scale],bias=[module.w2_scale_bias],
                            scale=[module.w2_weight_scale],split_item=2,group_type=0,output_dtype=torch.bfloat16)
                result=[torch.zeros(total,h,dtype=torch.bfloat16)]
            if mutate:
                mutate(role,args)
            edge.gmm(first,(),args,result)
        return edge.call['physical_reads']

    @staticmethod
    def session(group,owner,modules,applied):
        from dcatpfi_tools.service_ep_scale import PhysicalSession
        from fault_injection.b3.service_expert_binding import Inventory,Site
        # Narrow CPU tensors and a model-free transport stand-in. The
        # device-facing Inventory checks are deliberately not qualified.
        inv=object.__new__(Inventory)
        inv.cache=owner.cache
        inv.identity=owner.identity
        inv.epoch=owner.identity['boot']
        inv.runner=owner.runner
        inv.ops=object()
        inv.adapter=PhysicalSession
        inv.targets={}
        inv.placement=group.gather_placement()
        comm=NS()
        dp=GroupCoordinator(owner.identity,'dp')
        inv.layers=[]
        for layer in owner.by_layer:
            mod=modules[layer]
            mod.moe_config.dp_group=dp
            inv.layers.append(Site(layer,'L'+str(layer),mod,None,comm,8,256,2048,4,True))
        return PhysicalSession(owner,inv,applied)

    @staticmethod
    def hook_reader(reader):
        """Use the product attachment loop over CPU-only framework objects."""
        from contextlib import nullcontext
        from dcatpfi_tools import service_ep_scale as api
        def original(*args,**kw):return None
        reader.dp.gather=reader.dp.scatter=original
        reader.dp.all_gather=saved=reader.dp.all_gather
        hooks={api.GMM:original,'npu_moe_token_unpermute':original}
        reader.ops=reader.inv.ops=NS(**hooks)
        for site in reader.sites:
            layer=reader.inv.cache.model.get_submodule(reader.inv.cache.prefix+'.'+str(site.layer))
            layer.mlp.forward=site.module._select_experts=original
        comm=reader.site.comm
        comm.token_dispatcher=NS(token_dispatch=original,token_combine=original)
        comm.finalize=original
        modules=reader_modules(reader.inv.identity,reader.dp)
        source=nullcontext()
        if not hasattr(api,'ep_reader_stack'):
            # Preserve the existing source fixture only for frozen wheels.
            for k in (_PARALLEL,_ASCEND,_BASE):
                modules[k].test_sha=api.MODULES[k]
            source=patch('fault_injection.b3.service_qsa_input._digest',side_effect=lambda m:m.test_sha)
        modules[api.PREFIX+'moe_comm_method']=NS(_EXTRA_CTX=NS(moe_comm_method=comm))
        # These CPU hooks only attach and retire. Keep the discovery mock's
        # actual capacity and never create Worker pages in the host /dev/shm.
        from pathlib import Path
        identity=reader.inv.identity
        capacity=identity['capacity']
        with patch.dict(sys.modules,modules),patch.object(torch.ops,'_C_ascend',NS(**{api.GMM_GATE:original})), \
             patch.dict(identity['runtime'],capacity=identity['runtime'].get('capacity',capacity),
                        max_batched_tokens=4096), \
             patch('dcatpfi_tools.service_ep_temporary.StepPages',autospec=True) as pages, \
             patch.object(reader.inv,'check_observer'), source:
            reader.attach()
            for stream in reader.streams:
                if (stream.rank,stream.column,stream.state['max_batched_tokens'])!=(
                        identity['rank'],tuple(identity['replica']['dp']),4096):
                    raise AssertionError('unexpected scheduler budget or DP member')
            pages.assert_called_once_with(Path('/dev/shm'),fingerprint([reader.group['run'],reader.decision,
                                          reader.inv.placement.identity]),reader.group['dp'],
                                          identity['rank'],capacity=capacity)
        return saved

    def test_stopped_is_not_cleaned(self):
        from dataclasses import replace
        from dcatpfi_tools.service_transition_evidence import Transition
        from dcatpfi_tools.service_dedicated import require_releasable,RestartPending
        from fault_injection.b3.service_expert_domain import W4_CODE
        for variant in (None,W4_CODE):
            group,owners,blocks=self.fixture(1,[0],name=variant,sp=False,restart=True)
            ready=[o.precommit() for o in owners]
            with self.assertRaisesRegex(ValueError,'EP_SCALE_RECEIPT'):
                replace(group,restart_key=None).reconcile(ready,phase='ready')
            applied=[o.install(ready) for o in owners]
            sessions=[self.session(group,o,modules,applied) for o,modules in zip(owners,blocks,strict=True)]
            ctx=Transition(group.service,3,'tester',(7,11),True,True,False,'disable')
            measured=[]
            def retire(reader):
                saved=self.hook_reader(reader)
                self.assertIsNot(reader.dp.all_gather,saved)
                with patch.object(torch,'npu',create=True) as npu:
                    for key in (replace(ctx,prefix=False),replace(ctx,owner='other'),
                                replace(ctx,generation=4),replace(ctx,ranks=(11,7))):
                        with self.assertRaisesRegex(ValueError,'EP_STOP_GENERATION'):
                            reader.stop(key,'stop')
                    npu.synchronize.assert_not_called()
                    result=reader.stop(ctx,'stop')
                    self.assertEqual(npu.synchronize.call_count,2)
                self.assertIs(reader.dp.all_gather,saved)
                self.assertEqual(reader.persistent.phase,'restart_pending')
                with self.assertRaisesRegex(ValueError,'EP_STOP_BUSY'):
                    reader.stop(ctx,'stop')
                with self.assertRaisesRegex(ValueError,'EP_LINK_GENERATION'):
                    reader.check_pair()
                return result
            measured.append(retire(sessions[0]))
            def stop(rows):
                return group.stopped(applied,rows,ctx=ctx,operation='stop')
            with self.assertRaisesRegex(ValueError,'EP_STOP_INCOMPLETE'):
                stop(measured)
            measured.append(retire(sessions[1]))
            for k,bad in [('readback','0'*64),('operation','earlier'),('hooks',False),
                          ('boot','stale'),('recovery_proven',True),('decision','0'*64)]:
                with self.assertRaisesRegex(ValueError,'EP_STOP_RECEIPT'):
                    stop([measured[0],dict(measured[1],**{k:bad})])
            held=stop(measured)
            self.assertTrue(held['stop_proven'] and held['recovery_required'])
            self.assertFalse(held['recovery_proven'] or held['traffic_released']
                             or held['counts_as_online_clean'] or held['qualification_granted'])
            with self.assertRaises(RestartPending):
                require_releasable(held)

    def test_stop_rejects_lost_hook_entry_before_detaching_the_rest(self):
        from dcatpfi_tools.service_transition_evidence import Transition
        group,owners,blocks=self.fixture(1,[0],sp=False,restart=True)
        ready=[o.precommit() for o in owners]
        applied=[o.install(ready) for o in owners]
        ctx=Transition(group.service,3,'tester',(7,11),True,True,False,'disable')
        reader=self.session(group,owners[0],blocks[0],applied)
        self.hook_reader(reader)
        hidden=reader.pins.pop()
        try:
            with self.assertRaisesRegex(ValueError,'EP_STOP_HOOK_ROSTER'):
                reader.stop(ctx,'stop')
            self.assertEqual(owners[0].phase,'uncertain')
        finally:
            reader.pins.append(hidden)
            reader.detach()

    def test_stop_preserves_foreign_hook_and_rejects_rewritten_field(self):
        from dcatpfi_tools.service_transition_evidence import Transition
        group,owners,blocks=self.fixture(1,[0],sp=False,restart=True)
        ready=[o.precommit() for o in owners]
        applied=[o.install(ready) for o in owners]
        ctx=Transition(group.service,3,'tester',(7,11),True,True,False,'disable')
        for i,owner in enumerate(owners):
            reader=self.session(group,owner,blocks[i],applied)
            self.hook_reader(reader)
            if i:
                blocks[i][0].w2_weight_scale.fill_(0)
            else:
                foreign=reader.dp.all_gather=lambda:2
            with patch.object(torch,'npu',create=True), self.assertRaises((ValueError,RuntimeError)):
                reader.stop(ctx,'stop')
            self.assertEqual(owner.phase,'uncertain')
            if not i:
                self.assertIs(reader.dp.all_gather,foreign)

    def test_persistent_dispatch_links_real_owners_and_ignores_dummy(self):
        from fault_injection.b3.service_expert_domain import W4_CODE
        from fault_injection.b3.service_expert_join import read_link
        from dcatpfi_tools.service_ep_scale import ExpertScaleSession
        layers=[0,39]
        for variant in (None,W4_CODE):
            group,owners,blocks=self.fixture(1,layers,name=variant,sp=False)
            ready=[o.precommit() for o in owners]
            applied=[o.install(ready) for o in owners]
            table=group.gather_placement()
            self.assertEqual(table.members,(11,7))
            self.assertEqual(group.gather[2],8)
            # Engines in the opposite order to EP ownership. Only engine
            # 0 has work, both owners have real routes and dummy routes.
            ids=[[0,1,2,3,128,129,130,131]]*2
            counts=[2]*4+[0]*124
            parts=['a'*64,'b'*64]
            def proof(layer,i,dummy):
                owner=owners[i]
                module=blocks[i][layer]
                start=0 if i else 4
                order=tuple((row,choice) for choice in range(start,start+4) for row in (0,1))
                signed=[0]*16
                for dst,(row,col) in enumerate(order):
                    signed[8*row+col]=-dst
                frame=dict(dummy=dummy,total=1,runner='vllm.v1.worker.gpu.model_runner',
                           counts=[1],requests=['s'+str(i)],profile=False)
                reads=self.grouped_pair(owner,layer,module,sizes=counts)
                data=dict(frame=frame,part=parts[i],parts=parts,extent=1,sizes=counts,
                          ids=torch.tensor(ids),signed=torch.tensor(signed),final=torch.ones(1,1),
                          bad_scores=[],bad_prob=[],bad_input=[],bad_output=[],
                          plan=NS(local_order=order),physical_reads=reads)
                comm=object()
                edge=NS(site=NS(comm=comm),extra=NS(moe_comm_method=comm),call=data,
                        steps=1,records=[],completed=0,check_pair=lambda:None)
                ExpertScaleSession.finish(edge,data['final'])
                return dict(placement=table.identity,rank=owner.rank,layer=layer,boot=owner.boot,
                            group=owner.group,decision=owner.ballot,pending_join=True,steps=1,
                            completed_steps=edge.completed,first_failure=None,open_step=False,records=edge.records)
            reports=[[proof(layer,i,bool(i)) for i in range(2)] for layer in layers]
            def join(rows):
                return group.reconcile_gather(applied,rows)
            observers=[self.session(group,o,modules,applied) for o,modules in zip(owners,blocks,strict=True)]
            for i,observer in enumerate(observers):
                observer.check_pair()
                self.assertTrue(all(not r['steps'] for r in observer.report()))
                observer.tracks[0].extend(reports[0][i]['records'])
                with self.assertRaisesRegex(ValueError,'EP_LINK_INCOMPLETE'):
                    observer.report()
                observer.tracks[1].extend(reports[1][i]['records'])
                observer.rounds=1
                observer.cursor=1
                with self.assertRaisesRegex(ValueError,'EP_LINK_INCOMPLETE'):
                    observer.report()
                observer.cursor=0
            reports=list(zip(*(o.report() for o in observers),strict=True))
            observers[1].decision='different'
            with self.assertRaisesRegex(ValueError,'EP_LINK_GENERATION'):
                observers[1].check_pair()
            reports=[list(p) for p in reports]
            result=join(json.loads(json.dumps(reports)))
            self.assertEqual(result['business_pairs'],16)
            self.assertEqual([x['remote_to_idle'] for x in result['readers']],[0,4,0,4])
            self.assertTrue(all(c==dict(changed=4,unchanged=0,unresolved=0)
                                for x in result['readers'] for c in x['changed_slots'].values()))
            self.assertTrue(result['all_owners_routed'])
            self.assertFalse(result['recovery_proven'] or result['qualification_granted'])
            self.assertIsNone(result['actual_consumption'])
            self.assertEqual(join([[proof(layer,i,True) for i in range(2)]
                                   for layer in layers])['business_pairs'],0)
            self.check_unretained_readers(reports,table,join)
            for wrong,code in ((reports[::-1],'ORIGIN'),(reports[:-1],'LAYERS'),
                               ([reports[0][1:],reports[1]],'ROSTER')):
                with self.assertRaisesRegex(ValueError,'EP_READ_'+code):
                    join(wrong)
            for key,bad in (('receipt','c'*64),('source','e'*64),('decision','a'*64),
                            ('role','w13'),('branch','w8_mega'),('writer_count',True)):
                wrong=deepcopy(reports)
                record=wrong[0][1]['records'][0]
                record['physical_reads'][1][key]=bad
                record['read_link']=read_link(record)
                with self.assertRaisesRegex(ValueError,'EP_READ_LINK'):
                    join(wrong)
            wrong=deepcopy(reports)
            record=wrong[1][0]['records'][0]
            record['frame']['requests']=['new']
            with self.assertRaisesRegex(ValueError,'EP_READ_LINK'):
                join(wrong)
            record['read_link']=read_link(record)
            with self.assertRaisesRegex(ValueError,'EP_READ_SCHEDULE'):
                join(wrong)
            record['bad_output']=[0]
            record['read_link']=read_link(record)
            with self.assertRaisesRegex(ValueError,'INVALID_BUSINESS'):
                join(wrong)
            wrong=deepcopy(reports)
            wrong[0][1]['boot']='previous-generation'
            with self.assertRaisesRegex(ValueError,'EP_READ_ORIGIN'):
                join(wrong)

    def check_unretained_readers(self,reports,table,join):
        from fault_injection.b3.quant_squeeze import Span
        from fault_injection.b3.service_dispatch_ops import checked_dispatch
        from fault_injection.b3.service_expert_join import Stream
        streamed=deepcopy(reports)
        for layer in streamed:
            group=[row['rank'] for row in layer]
            frames=[row['records'][0]['frame'] for row in layer]
            for row in layer:
                rank=row['rank']
                state=Stream(rank,group,table,False,generation=row['decision'])
                event=row['records'].pop()
                ids=torch.tensor(event['ids'])
                plan=checked_dispatch(ids,ids,torch.tensor(event['expanded']),torch.tensor(event['sizes']),
                        [Span('physical',0,len(ids))],experts=256,local_start=state.slots[0])
                self.assertFalse(state.complete(event,frames,plan,1))
                row['stream']=state.snapshot()
        live=join(json.loads(json.dumps(streamed)))
        self.assertEqual(live['business_pairs'],16)
        for reader in live['readers']:
            self.assertEqual((reader['dispatch_steps'],reader['routed_reads']),(1,2))
            self.assertEqual((reader['retained_steps'],reader['read_steps'],reader['sample_complete']),
                             (0,[],False))
        for key,bad,reason in (('reads',None,'LINK'),('generation','old','GENERATION')):
            wrong=deepcopy(streamed)
            wrong[0][1]['stream'][key]=bad
            with self.assertRaisesRegex(ValueError,'EP_READ_'+reason):
                join(wrong)
        wrong=deepcopy(streamed)
        wrong[0][1]['stream']['reads'][1]['receipt']=fingerprint('other')
        with self.assertRaisesRegex(ValueError,'EP_READ_LINK'):
            join(wrong)
        wrong=deepcopy(streamed)
        for report in wrong[1]:
            report['stream']['schedule']=fingerprint('another batch on both ranks')
        with self.assertRaisesRegex(ValueError,'EP_READ_SCHEDULE'):
            join(wrong)

    def test_bound_grouped_reads_are_not_routing_evidence(self):
        from fault_injection.b3.service_expert_domain import W4_CODE
        for variant in (None,W4_CODE):
            group,owners,blocks=self.fixture(1,[0],name=variant)
            ready=[o.precommit() for o in owners]
            with self.assertRaisesRegex(ValueError,'EP_READ_OWNER'):
                self.grouped_pair(owners[0],0,blocks[0][0])
            applied=[o.install(ready) for o in owners]
            with self.assertRaisesRegex(ValueError,'EP_NO_GATHER_PROOF'):
                group.gather_placement()
            ballot=group.reconcile(applied,phase='applied')['ballot']
            for owner,modules in zip(owners,blocks,strict=True):
                reads=self.grouped_pair(owner,0,modules[0])
                self.assertEqual([r['branch'] for r in reads],['w4_swiglu','w4_gmm'])
                self.assertTrue(all(r['decision']==ballot and r['writer_count']==1
                                    and r['actual_consumption'] is None and r['eligible_rows'] is None
                                    for r in reads))
                self.assertEqual(reads[0]['unit'],'persistent_weight' if variant else 'persistent_scale')
                for name,key in (('w13','weight_scale'),('w13','weight'),('w13','weight_assist_matrix'),
                                 ('w2','scale'),('w2','weight'),('w2','bias')):
                    def replace_view(role,kw):
                        if role==name:
                            kw[key]=[kw[key][0].clone()]
                    with self.assertRaisesRegex((ValueError,RuntimeError),'GROUP_(WEIGHT|FORMAT|FUSION)'):
                        self.grouped_pair(owner,0,modules[0],mutate=replace_view)
                with self.assertRaisesRegex(ValueError,'EP_READ_PIN'):
                    self.grouped_pair(owner,0,modules[1])
            with self.assertRaisesRegex(ValueError,'EP_READ_PIN'):
                self.grouped_pair(owners[0],0,blocks[1][0])

    def column_env(self):
        # Only the installed Ascend types and file fingerprints are stand-ins.
        from fault_injection.b3 import service_expert_binding as binding
        self.enterContext(patch.object(binding,'sources',return_value={}))
        self.enterContext(patch.object(binding,'SOURCES',{}))
        self.enterContext(patch.object(binding,'inspect_path',side_effect=lambda mlp,model:
                                       mlp.experts.routed_experts.comm))
        self.enterContext(patch.object(binding,'gather_for',side_effect=lambda m:m.comm))

    def test_column_binding_rejects_unverified_geometry_and_trial(self):
        from fault_injection.b3.service_expert_binding import Inventory, EP_ALL
        from dcatpfi_tools.service_ep_gather_step import ColumnReaders
        self.column_env()
        group,owners,blocks=self.fixture(2,[0],sp=False,restart=True,columns=True)
        first=owners[0]
        m=blocks[0][0]
        def bind():
            return ColumnReaders(first,sys.modules['torch_npu'])
        with self.assertRaisesRegex(ValueError,'GROUP_EP_PROFILE'):
            Inventory(first.runner,first.identity,first.cache,sys.modules['torch_npu'],
                      names=EP_ALL,ep_reader=ColumnReaders,ep_layers=True)
        with patch.object(m.moe_config,'tp_size',2):
            with self.assertRaisesRegex((ValueError,RuntimeError),'EP_LAYER_GROUP'):
                bind()
        with patch.object(m.moe_config.dp_group,'ranks',list(reversed(m.moe_config.dp_group.ranks))):
            with self.assertRaisesRegex(ValueError,'GROUP_EP_COLUMN_MAP'):
                bind()
        with patch.object(m.moe_config,'is_sequence_parallel',True):
            with self.assertRaisesRegex(ValueError,'GROUP_EP_COLUMN_MAP'):
                bind()
        with patch.dict(first.identity,capacity=8):
            with self.assertRaisesRegex(ValueError,'GROUP_EP_COLUMNS'):
                bind()
        cfg=first.runner.vllm_config.model_config.hf_text_config
        with patch.object(cfg,'moe_intermediate_size',8):
            with self.assertRaisesRegex((ValueError,RuntimeError),'GENERATION_DRIFT|GROUP_LAYOUT_'):
                bind()
        self.assertTrue(all(o.phase=='ready' and o.prepared is None for o in owners))

    def test_ep4_gather_tensor_receipts(self):
        from dcatpfi_tools.service_ep_gather_step import ColumnReaders, schedule
        self.column_env()
        from fault_injection.b3.service_expert_domain import W4_CODE
        def initialize(rank,modules):
            m=modules[0]
            m.apply_router_weight_on_input=False
            m.moe_config.pcp_size=1
            # Expert zero is unchanged for one role in signed-code mode.
            m.w13_weight[0].fill_(0x77777777)
        for name,early in ((W4_CODE,False),(None,False),(W4_CODE,True)):
            group,owners,blocks=self.fixture(2,[0],name=name,alter=initialize,sp=False,restart=True,columns=True)
            readers=[ColumnReaders(o,sys.modules['torch_npu']) for o in owners]
            self.assertTrue(all(r.sites[0].local==4 and not r.inventory.targets for r in readers))
            ready=[w.precommit() for w in owners]
            applied=[w.install(ready) for w in owners]
            for r in readers:
                with self.assertRaises((RuntimeError,ValueError)):
                    r.applied(applied[:-1])
                r.applied(applied)
            tp,ep,count,k,_=group.routing
            slots=count//len(ep)
            key=fingerprint('generation')
            frame=schedule(dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=['r'],
                token_row_ranges={'r':[0,3]}),[17,18,19],{'r':(key,1)},dummy=False,local=3)
            idle=schedule(None,None,{},dummy=True,local=1)
            scores=torch.arange(3*count,dtype=torch.float32).reshape(3,count)
            padded=torch.zeros_like(scores)
            padded[0].fill_(float('nan'))
            gathered=torch.cat((scores,padded))
            order=[(i%len(ep))*slots+i//len(ep) for i in range(k)]
            ids=torch.tensor([order[::-1],order,order]+[list(range(k))]*3,dtype=torch.int32)
            weights=torch.full(ids.shape,1/k)
            weights[3].fill_(float('nan'))
            reports=[]
            for n,(owner,modules) in enumerate(zip(owners,blocks,strict=True)):
                m=modules[0]
                rank=owner.rank
                col=m.moe_config.dp_group
                real=rank in tp[0]
                comm=m.comm
                dispatcher=comm.token_dispatcher
                ctx=NS(moe_comm_method=comm,moe_comm_type=NS(name='ALLGATHER'),in_profile_run=False)
                h=m.w13_weight.shape[1]
                mid=m.w2_weight.shape[1]
                with patch.object(m.moe_config,'dp_group',NS(ranks=col.ranks)):
                    with self.assertRaisesRegex(ValueError,'EP_COLUMN_DRIFT'):
                        readers[n].begin(0,step=8,dispatch=ctx,frame=frame if real else idle)
                obj=readers[n].begin(0,step=8,dispatch=ctx,frame=frame if real else idle)
                kwargs=dict(gate=scores if real else padded[:1],padded=scores if real else padded,
                            gathered=gathered,column=col,selector=gathered,weights=weights,ids=ids)
                other=NS(token_dispatcher=dispatcher)
                ctx.moe_comm_method=other
                with self.assertRaisesRegex(ValueError,'EP_GATHER_BRANCH'):
                    obj.selection(**kwargs)
                ctx.moe_comm_method=comm
                with self.assertRaisesRegex(ValueError,'EP_GATHER_INPUT'):
                    obj.selection(**dict(kwargs,selector=gathered.clone()))
                obj.selection(**kwargs)
                idx=ep.index(rank)
                local=(ids//slots)==idx
                ordered=sorted(torch.where(local.flatten())[0].tolist(),key=lambda v:int(ids.flatten()[v]))
                expanded=torch.zeros(ids.numel(),dtype=torch.int32)
                for j,index in enumerate(ordered):
                    expanded[index]=-j
                count_list=torch.bincount((ids[local]%slots).long(),minlength=slots)
                token=NS(topk_ids=ids,topk_weights=weights,routing=NS(expert_map=m.ascend_expert_map,
                         apply_router_weight_on_input=False,global_redundant_expert_num=0))
                meta=NS(expanded_row_idx=expanded,topk_weights=weights*local)
                dispatched=NS(group_list=count_list,group_list_type=1,combine_metadata=meta,
                              hidden_states=torch.ones((ids.numel(),h),dtype=torch.int8),
                              dynamic_scale=torch.ones(ids.numel()))
                obj.dispatched(dispatcher,token,dispatched)
                first=dict(group_list=count_list,group_list_type=1,x=dispatched.hidden_states,
                           x_scale=dispatched.dynamic_scale,weight=[m.w13_weight],dequant_mode=0,
                           weight_scale=[m.w13_weight_scale],weight_assist_matrix=[m.w13_scale_bias])
                obj.before_projection(True,first)
                activated=(torch.full((ids.numel(),mid),3,dtype=torch.int8),torch.ones(ids.numel()))
                dispatched.hidden_states.zero_()  # legitimate temporary storage reuse
                obj.projected_call(True,first,activated)
                second=dict(group_list=count_list,group_list_type=1,x=[activated[0]],
                           per_token_scale=[activated[1]],weight=[m.w2_weight],scale=[m.w2_weight_scale],
                           bias=[m.w2_scale_bias],split_item=2,group_type=0,output_dtype=torch.bfloat16)
                obj.before_projection(False,second)
                projected=torch.ones((ids.numel(),h),dtype=torch.bfloat16)
                obj.projected_call(False,second,[projected])
                local_output=torch.ones((len(ids),h),dtype=torch.bfloat16)
                obj.unpermuted(dict(sorted_indices=expanded.abs(),permuted_tokens=projected,
                                    probs=meta.topk_weights.bfloat16()),local_output)
                obj.combined(dispatcher,dict(hidden_states=projected,combine_metadata=meta),local_output)
                obj.before_scatter(col,local_output,0)
                recv=torch.full((3,h),2,dtype=torch.bfloat16)
                obj.after_scatter(col,recv)
                crop=recv[:3 if real else 1]
                # A local DP crop can be a TP partial. Replicated shared
                # weights require the other ordering: TP SUM before add.
                if early:
                    team=tp[0 if real else 1]
                    j=team.index(rank)
                    peer=NS(ranks=list(team),rank_in_group=j,world_size=len(team))
                    sh=NS(moe_config=NS(tp_group=peer),weights_replicated=True,
                          parallel_mode=lambda:NS(name='SHARED_EXPERT_DATA_PARALLEL_ONLY'))
                    run=NS(routed_experts=m,ascend_shared_experts=sh,
                           _should_reduce_routed_before_combine=lambda:True,
                           _fused_output_is_reduced=False,_shared_gate_add_enabled=False,
                           _megamoe_shared_expert_fused=False,routed_output_transform=None,
                           _plain_tail_add=True,routed_scaling_factor=1)
                    splits=[torch.full(((len(crop)+1)//2,h),1+i,dtype=torch.bfloat16) for i in (0,1)]
                    splits[1][-1].fill_(11)  # tail padding must be excluded
                    metadata=(len(crop),1)
                    with patch.object(run,'_shared_gate_add_enabled',True):
                        with self.assertRaisesRegex(ValueError,'EP_SHARED_DP_BRANCH'):
                            obj.before_shared_gather(run,peer,splits[j],metadata,0)
                    with self.assertRaisesRegex(ValueError,'EP_SHARED_DP_SPLIT'):
                        obj.before_shared_gather(run,peer,splits[j],(len(crop),0),0)
                    obj.before_shared_gather(run,peer,splits[j],metadata,0)
                    full=torch.cat(splits)
                    shared=full[:len(crop)]
                    with self.assertRaisesRegex(ValueError,'EP_SHARED_DP_CROP'):
                        obj.after_shared_gather(peer,full,shared.clone())
                    obj.after_shared_gather(peer,full,shared)
                    with self.assertRaisesRegex(ValueError,'EP_ROUTED_SOURCE'):
                        obj.before_routed_sum(peer,shared)
                    obj.before_routed_sum(peer,crop)
                    crop.fill_(4)  # original DP input 2 was saved before the in-place TP sum
                    obj.after_routed_sum(peer,crop)
                    merged=shared+crop
                    with self.assertRaisesRegex(ValueError,'EP_ROUTED_ADD'):
                        obj.shared_join(run,add_args=(shared,crop.clone()),add_result=merged,reader=merged,foreach=False)
                    obj.shared_join(run,add_args=(shared,crop),add_result=merged,reader=merged,foreach=False)
                elif name is None:
                    team=tp[0 if real else 1]
                    j=team.index(rank)
                    peer=NS(ranks=list(team),rank_in_group=j)
                    shared=torch.full_like(crop,1+j)
                    joined=shared+crop
                    evidence=dict(shared=shared,add_args=([shared],[crop]),add_result=[joined],
                                  value=joined,foreach=True)
                    with self.assertRaisesRegex(ValueError,'EP_TP_GROUP'):
                        obj.before_tp_sum(col,**evidence)
                    with self.assertRaisesRegex(ValueError,'EP_SHARED_SOURCE'):
                        obj.before_tp_sum(peer,**dict(evidence,shared=shared.clone()))
                    obj.before_tp_sum(peer,**evidence)
                    joined.fill_(7)  # in-place TP result, pre-call samples must survive
                    with self.assertRaisesRegex(ValueError,'EP_TP_READER'):
                        obj.after_tp_sum(peer,joined,joined.clone())
                    obj.after_tp_sum(peer,joined,joined)
                with self.assertRaisesRegex(ValueError,'EP_GATHER_LOCAL_READER'):
                    obj.returned(column=col,scatter_input=local_output,received=recv,crop=crop,reader=crop.clone())
                result=obj.returned(column=col,scatter_input=local_output,received=recv,crop=crop,reader=crop)
                with self.assertRaisesRegex(ValueError,'EP_COLUMN_PENDING'):
                    readers[n].complete(dict(result))
                readers[n].complete(result)
                with self.assertRaisesRegex(ValueError,'EP_COLUMN_SEQUENCE'):
                    readers[n].begin(0,step=8,dispatch=ctx,frame=frame if real else idle)
                reports.append(result)
            def checked(rs):
                return group.reconcile_gather_calls(applied,json.loads(json.dumps(rs)),layer=0,step=8)
            receipt=checked(reports)
            self.assertEqual(receipt['business_pairs'],3*k)
            self.assertGreater(receipt['dp_sum_words'],0)
            for seen in (receipt['tp_reduction_observed'],receipt['shared_join_observed'],receipt['tp_sum_words']>0):
                self.assertEqual(seen,early or name is None)
            if early:
                self.assertEqual(receipt['shared_rows_by_tp'],[[2,1],[0,0]])
                self.assertEqual(receipt['endpoint'],'reader_after_routed_sum_and_shared_add')
                for failure,reason in [('origin','EP_SHARED_DP_RETURN'),('order','EP_TP_MODE'),
                                       ('crop','EP_SHARED_DP_RETURN'),('result','EP_SUM_VALUE')]:
                    changed=deepcopy(reports)
                    row=changed[1]
                    if failure=='origin':
                        row['shared_dp']['parts'].reverse()
                    if failure=='order':
                        row['tp_tail']['mode']='add'
                    if failure=='crop':
                        row['shared_dp']['metadata'][1]=0
                    if failure=='result':
                        for field in ('joined','next_read'):
                            row['tp_tail'][field]['words'][0]=0
                    row['observation']=fingerprint({k:v for k,v in row.items() if k!='observation'})
                    with self.assertRaisesRegex(ValueError,reason):
                        checked(changed)
            self.assertGreater(sum(x['remote_idle'] for x in receipt['owners']),0)
            self.assertGreater(sum(x['bad_scores'] for x in receipt['excluded_observations']),0)
            self.assertFalse(receipt['final_contribution_proven'] or receipt['qualification_granted'])
            from dataclasses import replace
            from dcatpfi_tools.service_transition_evidence import Transition
            from dcatpfi_tools.service_dedicated import RestartPending, require_releasable
            ctx=Transition(group.service,3,'tester',tuple(o.rank for o in owners),True,True,False,'disable')
            with patch.object(torch,'npu',create=True) as npu:
                with self.assertRaisesRegex(ValueError,'EP_STOP_GENERATION'):
                    readers[1].stop(replace(ctx,generation=4),'off')
                npu.synchronize.assert_not_called()
                stopped=[reader.stop(ctx,'off') for reader in readers]
                self.assertEqual(npu.synchronize.call_count,8)
            self.assertTrue(all(o.phase=='restart_pending' for o in owners))
            with self.assertRaisesRegex(ValueError,'EP_STOP_INCOMPLETE'):
                group.stopped(applied,stopped[:-1],ctx=ctx,operation='off')
            with self.assertRaisesRegex(ValueError,'EP_STOP_RECEIPT'):
                group.stopped(applied,stopped[::-1],ctx=ctx,operation='off')
            held=group.stopped(applied,stopped,ctx=ctx,operation='off')
            self.assertTrue(held['restart_required'] and held['stop_proven'])
            self.assertFalse(held['traffic_released'] or held['recovery_proven'] or held['counts_as_online_clean'])
            with self.assertRaises(RestartPending):
                require_releasable(held)
            if name==W4_CODE:
                self.assertGreater(sum(x['operands']['w13']['unchanged'] for x in receipt['owners']),0)
            with self.assertRaisesRegex(ValueError,'EP_GATHER_GROUP'):
                checked(reports[:-1])
            changed=deepcopy(reports)
            r=next(x for x in changed if x['rank'] in tp[0])
            r['dp_send'][0]['words'][0]=0
            r['observation']=fingerprint({k:v for k,v in r.items() if k!='observation'})
            with self.assertRaisesRegex(ValueError,'EP_SUM_VALUE'):
                checked(changed)
            if name is None:
                for failure,reason in [('missing','INCOMPLETE'),('order','RETURN'),('reader','RETURN')]:
                    changed=deepcopy(reports)
                    r=changed[0]
                    if failure=='missing':
                        del r['tp_tail']
                    elif failure=='order':
                        r['tp_tail']['members'].reverse()
                    else:
                        r['tp_tail']['receive']['words'][0]=0
                    r['observation']=fingerprint({k:v for k,v in r.items() if k!='observation'})
                    with self.assertRaisesRegex(ValueError,'EP_TP_'+reason):
                        checked(changed)
            for label,value,reason in (
                ('parts',reports[0]['parts'][::-1],'TRANSFER'),('bad_prob',[0],'BUSINESS_bad_prob'),
                ('returned',reports[0]['returned'][::-1],'CROP'),
                ('bad_output',[0],'BUSINESS_bad_output'),('column',reports[0]['column'][::-1],'RECEIPT'),
                ('boot','stale','RECEIPT'),('score_rows',reports[0]['score_rows'][::-1],'GATE_MISMATCH')):
                changed=deepcopy(reports)
                changed[0][label]=value
                changed[0]['observation']=fingerprint({k:v for k,v in changed[0].items() if k!='observation'})
                with self.assertRaisesRegex(ValueError,'EP_GATHER_'+reason):
                    checked(changed)

    def test_ep4_require_usable_request_ranges(self):
        from dcatpfi_tools.service_ep_gather_step import schedule
        r=dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=['b','a'],
               token_row_ranges={'b':[0,2],'a':[2,3]})
        keys={x:(fingerprint(x),0) for x in 'ab'}
        rows=schedule(r,[8,9,3],keys,dummy=False,local=3)
        import numpy as np
        from dcatpfi_tools.service_ep_gather_step import from_v2
        runner=NS(req_states=NS(req_id_to_index={'a':3,'b':9}))
        batch=NS(req_ids=['b','a'],num_reqs=2,idx_mapping_np=np.array([9,3]),
                 num_scheduled_tokens=np.array([2,1]),query_start_loc_np=np.array([0,2,3]),
                 num_tokens=3,num_draft_tokens=0)
        self.assertEqual(from_v2(runner,batch,[8,9,3],keys,local=3),rows)
        batch.idx_mapping_np=np.array([3,9])
        with self.assertRaisesRegex(ValueError,'EP_V2_SOURCE'):
            from_v2(runner,batch,[8,9,3],keys,local=3)
        self.assertEqual(rows,[(fingerprint('b'),0,8),(fingerprint('b'),0,9),(fingerprint('a'),0,3)])
        for invalid in ([8,7,3],[8,8,3],[8,9,False]):
            with self.assertRaisesRegex(ValueError,'EP_V2_'):
                schedule(r,invalid,keys,dummy=False,local=3)
        with self.assertRaisesRegex(ValueError,'EP_DUMMY_REQUEST'):
            schedule(None,None,keys,dummy=True,local=1)

    def test_step_topology_and_inverse(self):
        from fault_injection.b3.service_expert_domain import W4_CODE
        def initialize(rank,modules):
            mod=modules[0]
            if mod.w13_weight.dtype==torch.int32:
                # Only W13 slot zero is saturated, W2 has a distinct condition.
                mod.w13_weight[0].fill_(0x77777777)
                return
            for alias,role in (('w1','w13'),('w2','w2')):
                weight=getattr(mod,role+'_weight')
                words=torch.full((weight.shape[0]*weight.shape[2],),0x3f800000,dtype=torch.int64)
                setattr(mod,'fused_'+alias+'_scale',words)
                setattr(mod,'cann_mega_moe_'+role+'_weight_list',list(weight.unbind(0)))
                setattr(mod,'cann_mega_moe_fused_'+alias+'_scale_list',
                        list(words.view(weight.shape[0],-1).unbind(0)))
        for width in (2,8):
            layer=0
            group,owners,blocks=self.fixture(width,[layer],name=W4_CODE if width==2 else None,
                                            alter=initialize,sp=False)
            ready=[w.precommit() for w in owners]
            applied=[w.install(ready) for w in owners]
            tp,ep,count,k,_=group.routing
            slots=count//len(ep)
            # One active source with nonsequential positions. The other
            # engine has only padding, yet receives actual remote work.
            token=[[fingerprint('stream'),0,i,fingerprint(['scores',i])] for i in (40,42)]
            real=[[0,i,v[-1]] for i,v in enumerate(token)]
            chosen=[list(reversed([slots*(j%len(ep))+j//len(ep) for j in range(k)]))]
            chosen+=[list(reversed([(j+len(ep)-1)%len(ep)*slots+4+j//len(ep) for j in range(k)]))]
            chosen+=[list(range(k))]
            reports=[]
            for w,modules in zip(owners,blocks,strict=True):
                rank=w.rank
                source=rank in tp[0]
                module=modules[layer]
                if width==2:
                    reads=self.grouped_pair(w,layer,module)
                else:
                    reads=[w.observe(layer,module,role,[getattr(module,role+'_weight')],[scale],fused=False)
                           for role,scale in [('w13',module.w13_weight_scale_fp32),('w2',module.w2_weight_scale)]]
                # Only the first TP slice holds the prepare inputs. The
                # finalize returned the requested rows to all TP readers.
                main=rank==tp[0][0]
                ids=deepcopy(chosen if main else [])
                tag=fingerprint((rank,'tensor'))
                reports.append(dict(group=group.digest,decision=w.ballot,rank=rank,boot=w.boot,ep=list(ep),
                    branch='AllToAllV',encoding=group.encoding,step=3,layer=layer,sp=False,sp_size=1,
                    reads=reads,source=token if source else [None],
                    returned=[[i,fingerprint(v[:3])] for i,v in enumerate(token)] if source else [None],
                    prepared=deepcopy(real+[None]) if main else [],mask=[True]*len(ids),
                    ids=ids,physical=deepcopy(ids),dispatch_output=tag,w13_input=tag,activation=tag,
                    w2_input=tag,w2_output=tag,combine_input=tag,final=tag,local_reader=tag))
            def check(rows):
                return group.reconcile_step(applied,rows,layer=layer,step=3)
            def bad(rows,index,key,value,reason):
                copy=deepcopy(rows)
                copy[index][key]=value
                with self.assertRaisesRegex(ValueError,reason):
                    check(copy)
            def order(xs):
                targets=sorted(range(len(xs)),key=lambda i:xs[i])
                return [targets.index(i) for i in range(len(xs))]
            flat=sum(chosen,[])
            for r in reports:
                number=ep.index(r['rank'])
                local=[v for v in flat if v//slots==number]
                sizes=[local.count(i+number*slots) for i in range(slots)]
                send=[sum(v//slots==i for v in sum(r['ids'],[])) for i in range(len(ep))]
                receive=[len(local) if rank==tp[0][0] else 0 for rank in ep]
                local_order=order(sum(r['ids'],[]))
                r.update(input_splits=send,output_splits=receive,combine_send=receive,combine_recv=send,
                         local=local_order,unpermute_local=local_order,counts=sizes,unpermute_global=order(sorted(local)))
                r['global']=r['unpermute_global']
            summary=check(json.loads(json.dumps(reports)))
            self.assertEqual(summary['business_pairs'],2*k)
            self.assertGreater(sum(x['remote_idle'] for x in summary['owners']),0)
            self.assertEqual(sum(x['excluded'] for x in summary['owners']),k)
            self.assertFalse(summary['qualification_granted'] or summary['write_authorized'])
            self.assertIsNone(summary['actual_consumption'])
            self.assertEqual(sum(x['operands']['w13']['unchanged'] for x in summary['owners']),
                             len(ep) if width==2 else 0)
            self.assertEqual(sum(x['operands']['w2']['changed'] for x in summary['owners']),2*k)
            with self.assertRaisesRegex(ValueError,'EP_ROUTE_SCOPE'):
                check(reports[:-1])
            bad(reports,-1,'ep',ep[::-1],'EP_STEP_IDENTITY')
            bad(reports,-1,'boot',reports[0]['boot'],'EP_STEP_IDENTITY')
            bad(reports,-1,'branch','MC2','EP_STEP_IDENTITY')
            bad(reports,0,'prepared',[real[0],real[0],None],'EP_SOURCE_MULTIPLICITY')
            bad(reports,0,'prepared',[[0,0,real[1][-1]],real[1],None],'EP_PREPARED_SCORES')
            bad(reports,0,'mask',[True,False,True],'EP_PREPARED_SCORES')
            bad(reports,0,'local_reader',fingerprint('stale'),'EP_STEP_EDGES')
            bad(reports,0,'reads',reports[-1]['reads'],'EP_ARGUMENT_LINK')
            bad(reports,0,'unpermute_local',reports[0]['local'][::-1],'EP_REVERSE_PERMUTATION')
            index=next(i for i,r in enumerate(reports) if len(r['global'])>1)
            bad(reports,index,'unpermute_global',reports[index]['global'][::-1],'EP_REVERSE_PERMUTATION')
            bad(reports,0,'combine_recv',[0]*len(ep),'EP_RETURN_SPLITS')
            bad(reports,1,'returned',[],'EP_RETURN_COUNT')
            bad(reports,1,'returned',reports[1]['returned'][::-1][:1]*2,'EP_RETURN_ORIGIN')
            # MC2: holes and second engine with only padding. A matching
            # histogram and a descriptor still cannot prove the inverse.
            mc=deepcopy(reports)
            for r in mc:
                r.update(branch='MC2',combine_mask=r['mask'],ep_recv=r['final'],combine_send=r['final'])
            opaque=check(mc)
            self.assertIsNone(opaque['business_pairs'])
            self.assertEqual(opaque['reason'],'EP_DISPATCH_MAP_UNOBSERVED')
            bad(mc,0,'combine_mask',[True,True,False],'EP_MC2_RETURN')
            for r in mc:
                vector=[[tp[0][0],i,j] for i,ids in enumerate(chosen)
                        for j,e in enumerate(ids) if ep[e//slots]==r['rank']]
                vector.sort(key=lambda x:chosen[x[1]][x[2]])
                r.update(received=vector,combine_index=vector)
            self.assertEqual(check(mc)['business_pairs'],2*k)
            bad(mc,index,'combine_index',mc[index]['received'][::-1],'EP_MC2_INDEX')
            bad(mc,index,'counts',[0]*slots,'EP_MC2_COUNTS')
            # The destination map must retain the physical hole.
            hole=deepcopy(mc)
            for key in ('mask','combine_mask'):
                hole[0][key]=[True,False,True,True]
            for key in ('prepared','ids','physical'):
                hole[0][key].insert(1,None if key=='prepared' else list(range(k)))
            with self.assertRaisesRegex(ValueError,'EP_MC2_(ORIGIN|DESTINATION)'):
                check(hole)
            for rank_report in hole:
                routes=[[r,row+int(row>0),j] for r,row,j in rank_report['received']]
                rank_report.update(received=routes,combine_index=routes)
            self.assertEqual(check(hole)['business_pairs'],2*k)
            # The same sources are replicated for AllGather; the EP
            # owner of each routed expert must still appear exactly once.
            gathered=deepcopy(reports)
            for r in gathered:
                selected=[i for i,e in enumerate(flat) if ep[e//slots]==r['rank']]
                selected.sort(key=lambda i:flat[i])
                expanded=[-selected.index(i) if i in selected else 0 for i in range(len(flat))]
                r.update(branch='AllGather',ids=chosen,physical=chosen,prepared=real+[None],
                         mask=[True]*len(chosen),expanded=expanded,unpermute=list(map(abs,expanded)))
            self.assertEqual(check(gathered)['business_pairs'],2*k)
            bad(gathered,index,'unpermute',[0]*len(flat),'EP_GATHER_INVERSE')
            if width==8:
                for branch in ('MegaMoE','FusedMC2'):
                    fused=[dict(r,branch=branch,fused_output=r['final'],finalize_input=r['final']) for r in mc]
                    with self.assertRaisesRegex(ValueError,'EP_OPERATION_READER'):
                        check(fused)
                    for w,modules,row in zip(owners,blocks,fused,strict=True):
                        m=modules[0]
                        reads=[]
                        for role,alias in [('w13','w1'),('w2','w2')]:
                            mega=branch=='MegaMoE'
                            weights=(getattr(m,'cann_mega_moe_'+role+'_weight_list')
                                     if mega else [getattr(m,role+'_weight')])
                            scales=(getattr(m,'cann_mega_moe_fused_'+alias+'_scale_list')
                                    if mega else [getattr(m,'fused_'+alias+'_scale')])
                            reads.append(w.observe(layer,m,role,weights,scales,fused=True,mega=mega))
                        row.update(reads=reads)
                    self.assertIsNone(check(fused)['business_pairs'])
                    bad(fused,index,'counts',[0]*slots,'EP_FUSED_COUNTS')
                    bad(fused,index,'finalize_input',fingerprint('alien'),'EP_FUSED_RETURN')

    def test_w8_actual_mirror_and_down_reader(self):
        group,owners,blocks=self.fixture(8,[20])
        ready=[o.precommit() for o in owners]
        group.reconcile([o.install(ready) for o in owners],phase='applied')
        for owner,modules in zip(owners,blocks,strict=True):
            module=modules[20]
            def read(role,scale):
                return owner.observe(20,module,role,[getattr(module,role+'_weight')],[scale],fused=False)
            for role,t in [('w13',module.w13_weight_scale_fp32),('w2',module.w2_weight_scale)]:
                result=read(role,t)
                self.assertEqual((result['role'],result['branch']),(role,'w8_gmm'))
                self.assertIsNone(result['actual_consumption'])
                with self.assertRaisesRegex((RuntimeError,ValueError),'W8_OPERAND'):
                    read(role,t.clone())
            with self.assertRaisesRegex((RuntimeError,ValueError),'W8_OPERAND'):
                read('w13',module.w13_weight_scale)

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
