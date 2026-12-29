"""Structural observations on DP2 must never create an activation candidate."""
from enum import Enum
import json
import os
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3 import service_moe as moe, service_worker as worker
from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
from test_service_replicas import topology


def fixture(model, index, local, label, sp, tp=None, ep_members=None):
    q = model == 'q4'
    width, count, stop = (2, 256, 1) if q else (8, 384, 40)
    if tp is not None:
        width=tp
    with patch.dict(os.environ, DCAT_SERVICE_PROFILE=model, DCAT_DISCOVERY_RUN_ID='a'*32):
        g = topology(width, index, local)
    if ep_members is not None:
        assert set(ep_members)==set(g['ep']) and len(ep_members)==len(g['ep'])
        g['ep']=list(ep_members)
    identity = dict(rank=g['rank'], profile=model, tp=g['tp'], ep=g['ep'], replica=g)
    owner = g['ep'].index(g['rank'])
    slots = count//len(g['ep'])
    table = torch.full((count,), -1, dtype=torch.int32)
    table[owner*slots:(owner+1)*slots] = torch.arange(slots)
    scheme = 'w4a8.w4a8' if label == 4 else 'w8a8.w8a8_dynamic'
    quant = type('FixtureScheme', (), {'__module__':'vllm_ascend.quantization.methods.'+scheme})()
    config = NS(num_experts=count, num_local_experts=slots)
    h, mid = (2048,512) if q else (5120,2304)
    tensor = lambda *shape: torch.empty(*shape, device='meta', dtype=torch.int8)
    expert = NS(moe_config=config, ascend_expert_map=table, dynamic_eplb=False,
                mix_placement=False, quant_method=NS(quant_method=quant),
                w13_weight=tensor(slots,mid if label==4 else mid*2,h),
                w2_weight=tensor(slots,h//2 if label==4 else h,mid))
    if label == 4:
        expert.w2_scale_bias = torch.empty(slots,h,16,dtype=torch.float32,device='meta')
    else:
        expert.fused_w2_scale_bias = [torch.empty(0, dtype=torch.float32)]
    mlp = NS(experts=NS(routed_experts=expert), is_sequence_parallel=sp, hash=False,
             gate=NS(tid2eid=None,weight=torch.empty(count,h,device='meta')))
    decoder = NS(mlp=mlp, layer_idx=stop-1, use_sequence_parallel=sp, use_hc_sequence_parallel=sp)
    body = NS(decoder_replay_start=stop, end_layer=stop, start_layer=0, decoder_replay_layers=None)
    path = 'language_model.model.layers.%d' % (stop-1)
    tree = {'language_model.model':body, path:decoder}
    def aliases(remove_duplicate):
        assert not remove_duplicate
        return [(path+'.mlp',mlp)]
    cfg = NS(hf_config=NS(model_type='qwen4_moe' if q else 'deepseek_v41',
                          architectures=['Qwen4MoeForConditionalGeneration' if q else 'DeepseekV41ForCausalLM']),
             hf_text_config=NS(model_type='qwen4_moe_text' if q else 'deepseek_v41_text',
                               num_hidden_layers=stop))
    v = 'v2' if q else 'v1'
    cls = type('Runner', (), dict(__module__='vllm_ascend.worker.'+v+'.model_runner'))
    run = cls()
    run.vllm_config = NS(model_config=cfg)
    run.model = NS(get_submodule=tree.__getitem__, named_modules=aliases)
    setattr(run, 'prepare_inputs' if q else '_prepare_inputs', lambda:None)
    return run, identity, expert


def observe(runner, identity):
    names = [OVERFLOW_NAME, ROUTING_NAME]
    with patch.object(worker,'candidate',side_effect=AssertionError('trial selector')), \
         patch.object(worker,'permit',side_effect=AssertionError('permission')):
        result = worker.resolve_sites(runner,None,names,identity,{})
    for n in names:
        if set(result[n]) != {'reason','candidate_only','inventory'}:
            raise ValueError(result[n]['reason'])
        assert result[n]['reason']=='DP2_EXPERT_DOMAIN_UNVERIFIED' and not result[n]['candidate_only']
    assert result[names[0]]['inventory'] is result[names[1]]['inventory']
    return json.loads(json.dumps(result[names[0]]['inventory']))


class Diagnostics(unittest.TestCase):
    def test_ep_ownership_without_trial(self):
        for model, width in [('q4',1),('q4',2),('v41',8)]:
            for label in (4,8):
                members = {}
                for d in range(2):
                    for i in range(width):
                        run, identity, obj = fixture(model,d,i,label,sp=False,tp=width)
                        info = observe(run, identity)
                        self.assertEqual(info['site'].split('.')[-2], '0' if model=='q4' else '39')
                        self.assertEqual(info['runner'], 'v2' if model=='q4' else 'v1')
                        self.assertEqual(info['cpu_map'], obj.ascend_expert_map.tolist())
                        self.assertFalse(info['ownership_proven'] or info['consumption_proven'])
                        self.assertIsNone(info['actual_dispatch'])
                        self.assertEqual(info['tensors']['w2_scale_bias'] is None, label==8)
                        self.assertEqual(info['tensors']['w13_weight']['shape'],list(obj.w13_weight.shape))
                        members[identity['rank']] = info['cpu_map']
                self.assertEqual(len(members),2*width)
                self.assertTrue(all(sum(x>=0 for x in vec)==1 for vec in zip(*members.values())))

    def test_no_host_copy_or_implicit_selection(self):
        run, identity, expert = fixture('v41',1,4,8,sp=True)
        expert.ascend_expert_map = torch.empty(384, device='meta', dtype=torch.int32)
        info = observe(run,identity)
        self.assertIsNone(info['cpu_map'])
        self.assertEqual(info['expert_map']['device'],'meta')
        self.assertTrue(info['flags']['mlp_sp'])
        self.assertEqual(info['tensors']['fused_w2_scale_bias']['first']['shape'], [0])
        with self.assertRaisesRegex(ValueError,'MOE_SEQUENCE_PARALLEL'):
            moe.target_layer(run,False)
        expert.ascend_expert_map = torch.zeros(4097,dtype=torch.int32)
        self.assertIsNone(observe(run,identity)['cpu_map'])

    def test_registration_is_shape_bound_and_never_dispatch(self):
        run, identity, _ = fixture('q4',1,1,8,sp=True)
        key = moe.PREFIX+'moe_comm_method'
        obj = ModuleType(key)
        types = Enum('Methods','ALLGATHER ALLTOALL MC2 FUSED_MC2')
        obj._MoECommMethods = {(k,(256,64)):NS(token_dispatcher=NS()) for k in types}
        obj._MoECommMethods[types.ALLGATHER,(256,32)] = False
        with patch.dict(sys.modules,{key:obj}), patch.object(moe, '_digest',return_value=moe.SOURCES['q4'][key]):
            info = observe(run,identity)
            self.assertEqual(set(info['registry']['registered']),{v.name for v in types})
            self.assertEqual(info['registry']['registered']['ALLGATHER']['method'],'SimpleNamespace')
            self.assertIsNone(info['actual_dispatch'])
        with patch.dict(sys.modules,{key:obj}), patch.object(moe, '_digest',return_value='changed'):
            info = observe(run,identity)
            self.assertFalse(info['registry']['source_matches_registration'])
            self.assertEqual(set(info['registry']['registered']),{v.name for v in types})
            self.assertIsNone(info['actual_dispatch'])

    def test_prepare_config_and_expert_config_can_disagree(self):
        for model,width in [('q4',1),('q4',2),('v41',8)]:
            run, ident, expert = fixture(model,0,0,8,sp=False,tp=width)
            cfg = expert.moe_config
            cfg.is_sequence_parallel, cfg.sp_size = False, 1
            cfg.moe_parallel_config = NS(all2all_backend='allgather_reducescatter')
            # Same count key, different prepare object. Never conclude the
            # active path from source, layer flags or the registry alone.
            key = moe.PREFIX+'moe_comm_method'
            stage = moe.PREFIX+'prepare_finalize'
            module = ModuleType(key)
            mode = Enum('Mode','ALLGATHER').ALLGATHER
            prepare = type('PrepareAndFinalizeWithAllGather', (), {'__module__':stage})()
            comm = NS(moe_config=cfg, prepare_finalize=prepare)
            module._MoECommMethods = {(mode,(cfg.num_experts,cfg.num_local_experts)):comm}
            with patch.dict(sys.modules,{key:module,stage:ModuleType(stage)}), patch.object(
                    moe,'_digest',side_effect=lambda m:moe.SOURCES[model][m.__name__]):
                for other, expected in [(cfg,False),(NS(is_sequence_parallel=True,sp_size=2),True),
                                        (NS(is_sequence_parallel=0,sp_size=True),None),(None,None)]:
                    prepare.moe_config=other
                    original=observe(run,ident)
                    site=original['registry']['registered']['ALLGATHER']
                    self.assertIsNone(original['actual_dispatch'])
                    self.assertFalse(original['flags']['mlp_sp'])
                    self.assertIs(original['expert_layout']['is_sequence_parallel'],False)
                    self.assertEqual(original['expert_layout'],site['communication_layout'])
                    self.assertTrue(site['prepare']['source_matches_registration'])
                    if other is None:
                        self.assertIsNone(site['prepare_layout'])
                        self.assertIsNone(site['same_comm_config'])
                    else:
                        self.assertIs(site['prepare_layout']['is_sequence_parallel'],expected)
                        self.assertIs(site['same_expert_config'], other is cfg)
                        self.assertIs(site['same_comm_config'], other is cfg)
                        if expected is None:
                            self.assertIsNone(site['prepare_layout']['sp_size'])

    def test_sp_disagreement_is_not_a_path_match(self):
        from replica_routes import allgather_layout
        run, ident, expert = fixture('q4',0,0,4,sp=False,tp=2)
        cfg = expert.moe_config
        cfg.__dict__.update(tp_size=1,dp_size=2,pcp_size=1,ep_size=4,tp_rank=0,dp_rank=0,pcp_rank=0,
                            ep_rank=ident['ep'].index(ident['rank']),sp_size=1,is_sequence_parallel=False,
                            moe_parallel_config=NS(all2all_backend='allgather_reducescatter'))
        key = moe.PREFIX+'moe_comm_method'
        stage = moe.PREFIX+'prepare_finalize'
        mod = ModuleType(key)
        mode = Enum('Mode','ALLGATHER').ALLGATHER
        prepare = type('PrepareAndFinalizeWithAllGather', (), {'__module__':stage})()
        prepare.moe_config=NS(**vars(cfg))
        mod._MoECommMethods = {(mode,(256,64)):NS(moe_config=cfg,prepare_finalize=prepare)}
        with patch.dict(sys.modules,{key:mod,stage:ModuleType(stage)}), patch.object(
                moe,'_digest',side_effect=lambda m:moe.SOURCES['q4'][m.__name__]):
            def align():
                return allgather_layout(ident,observe(run,ident))
            self.assertFalse(align()['same_config'])
            self.assertEqual(align()['upstream_unverified'], [])
            with patch.object(moe, '_digest', return_value='9'*64):
                info=observe(run,ident)
                result=allgather_layout(ident,info)
                self.assertEqual(result['upstream_unverified'],[key,stage])
                self.assertFalse(result['dispatch_proven'] or result['consumption_proven'])
                info['registry']['registered']['ALLGATHER']['prepare']['name']='Other'
                with self.assertRaisesRegex(ValueError,'UNPROVEN_PREPARE'):
                    allgather_layout(ident,info)
                info['registry']['registered']=None
                with self.assertRaisesRegex(ValueError,'UNPROVEN_REGISTRY'):
                    allgather_layout(ident,info)
            for name,value,why in [('ep_rank',0,'EXPERT_OWNER_LAYOUT'), ('dp_rank',1,'EXPERT_OWNER_LAYOUT'),
                                   ('sp_size',2,'UNPROVEN_SP'), ('is_sequence_parallel',None,'UNPROVEN_SP')]:
                with patch.object(prepare.moe_config,name,value),self.assertRaisesRegex(ValueError,why):
                    align()
            with patch.object(prepare.moe_config,'sp_size',2),patch.object(
                    prepare.moe_config,'is_sequence_parallel',True),self.assertRaisesRegex(
                        ValueError,'PREPARE_LAYOUT_DRIFT'):
                align()
            prepare.moe_config=None
            with self.assertRaisesRegex(ValueError,'EXPERT_OWNER_LAYOUT'):
                align()

    def test_wrong_group_missing_id_and_alias(self):
        for defect in ('tp','dp','ep','alias','role'):
            run, ident, _ = fixture('q4',0,1,8,sp=False)
            if defect=='alias':
                run.model.named_modules=lambda remove_duplicate:[]
            elif defect=='role':
                ident['profile']='v41'
            else:
                ident['replica'][defect]=[ident['rank']]*len(ident['replica'][defect])
            entry = worker.resolve_sites(run,None,[ROUTING_NAME],ident,{})[ROUTING_NAME]
            self.assertEqual(set(entry),{'reason'})
            self.assertIn('MOE_',entry['reason'])
