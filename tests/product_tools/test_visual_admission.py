import copy
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import torch
from torch import nn

from dcatpfi_tools.b3_public_names import service_public_names, internal_name
from dcatpfi_tools.service_encoder import encoder_fence
from dcatpfi_tools.service_transition_evidence import Transition
from fault_injection.b3.service_catalogue import (
    CONTRACTS, PATCH_PRECISION, PATCH_CAST, PATCH_PADDING, PATCH_PREVIOUS, describe,
)
from fault_injection.b3.service_visual_site import SOURCES, validate_group
from fault_injection.b3 import service_visual_site as visual


class Conv(nn.Conv3d):
    def _forward_conv(self, x):
        return nn.functional.conv3d(x, self.weight, self.bias, stride=self.stride,
                                    padding=self.padding, dilation=self.dilation, groups=self.groups)

    def forward_oot(self, x):
        return self._forward_conv(x)

    def forward(self, x):
        return self._forward_method(x)


class Patch(nn.Module):
    def __init__(self, q4):
        super().__init__()
        self.hidden_size, self.temporal_patch_size, self.patch_size = 4, 2, 16
        self.proj = Conv(3, 4, (2, 16, 16), stride=(2, 16, 16)) if q4 else nn.Linear(12, 4)
        if q4:
            self.proj._forward_method = self.proj.forward_oot

    def forward(self, x):
        return self.proj(x).view(len(x), self.hidden_size)


class Tower(nn.Module):
    def prepare_encoder_metadata(self, grid):
        return dict(pos_embeds=torch.ones(grid[0][1] * grid[0][2], 4))

    def forward(self, x, grid_thw):
        return self.patch_embed(x) + self.prepare_encoder_metadata(grid_thw)['pos_embeds']


class Block(nn.Module):
    def forward(self, x, cos, sin):
        return self.norm1(x)


class LinearTower(nn.Module):
    def forward(self, patches, n_vit_h, n_vit_w):
        return self.blocks[0](self.patch_embed(patches), None, None)


class Root(nn.Module):
    language_model_only = use_data_parallel = False

    def _process_image_input(self, x):
        return self.visual(x, grid_thw=[[1, 1, len(x)]])


class LinearRoot(nn.Module):
    config = NS(vision_patch_size=2, vision_dim=4)

    def _process_image_input(self, patches, vit_grid, llm_grid, types):
        return self._encode_image(patches, *vit_grid[0])

    def _encode_image(self, patches, n_vit_h, n_vit_w):
        return self.vision(patches, n_vit_h, n_vit_w)


class VisualInterface(unittest.TestCase):
    def rig(self, model):
        q4 = model == 'q4'
        root, tower = (Root(), Tower()) if q4 else (LinearRoot(), LinearTower())
        tower.patch_embed = Patch(q4)
        if q4:
            root.visual = tower
        else:
            root.vision = tower
            tower.blocks = nn.ModuleList([Block()])
            tower.blocks[0].norm1 = nn.RMSNorm(4)
        path = Path(self.enterContext(TemporaryDirectory())) / 'upstream.py'
        modules = {
            visual.QMODEL: NS(Qwen4ExpForConditionalGeneration=Root),
            visual.QTOWER: NS(Qwen3_VisionTransformer=Tower, Qwen3_VisionPatchEmbed=Patch),
            visual.QBASE: NS(Conv3dLayer=Conv), visual.QCONV: NS(AscendConv3dLayer=Conv),
            visual.VROOT: NS(AscendDeepseekV41ForCausalLM=LinearRoot),
            visual.VTOWER: NS(DeepseekV41ViT=LinearTower, DeepseekV41PatchEmbed=Patch),
            'vllm.distributed.parallel_state': NS(get_tp_group=lambda: NS(ranks=[4], rank_in_group=0, world_size=1)),
        }
        for name in SOURCES[model]:
            modules[name].__file__ = str(path)
        self.enterContext(patch.dict(sys.modules, modules))
        generation = 'v2' if q4 else 'v1'
        runner_cls = type('Runner', (NS,), {'__module__': f'vllm_ascend.worker.{generation}.model_runner'})
        mm = NS(get_limit_per_prompt=lambda kind: 1)
        family = 'qwen4_moe' if q4 else 'deepseek_v41'
        architecture = 'Qwen4MoeForConditionalGeneration' if q4 else 'DeepseekV41ForCausalLM'
        cfg = NS(multimodal_config=mm, hf_config=NS(model_type=family, architectures=[architecture]),
                 hf_text_config=NS(model_type=family+'_text'))
        layout = (dict(encoder_cache=NS(encoder_outputs={}, mm_features={}), prepare_inputs=lambda: None)
                  if q4 else dict(encoder_cache={}, _prepare_inputs=lambda: None, tmp_encoder_cache={},
                                  cpu_encoder_cache={}, cached={}, _pending_encoder_cache_copies=[]))
        runner = runner_cls(model=root.eval(), reset_encoder_cache=lambda: None,
                            vllm_config=NS(model_config=cfg), **layout)
        identity = dict(rank=4, tp=[4], boot='a', ep=None, profile=model, hardware='cpu',
                        plugin=False, runtime={}, versions={}, measure=False, software=dict(sha256='b'*64))
        return runner, identity, tower, path

    @torch.inference_mode()
    def test_declared_image_inventory_and_single_session(self):
        from fault_injection.b3.service_catalogue import PATCH_NAMES
        from fault_injection.b3.service_worker import Binding
        from fault_injection.b3.service_text_plan import TextSession
        from test_replica_switch import Pair,Q,targets
        pair=Pair(Q)
        ids,_=targets(pair.census,pair.modules)
        runner,_,tower,path=self.rig('q4')
        path.write_text('# no source whitelist',encoding='utf8')
        x=torch.arange(4*3*2*16*16).reshape(4,3,2,16,16).float()/127
        base=runner.model._process_image_input(x)
        for identity in ids.values():
            ranks=identity['tp']
            tp=NS(ranks=ranks,rank_in_group=ranks.index(identity['rank']),world_size=len(ranks))
            sys.modules['vllm.distributed.parallel_state'].get_tp_group=lambda:tp
            inv=visual.Inventory(runner,identity)
            with patch.object(visual,'inspect_tower',side_effect=AssertionError('rediscovery')):
                prior=None
                for generation,name in enumerate(PATCH_NAMES,1):
                    self.assertNotIn('permit',inv.discovery([name])[name])
                    rec,target,adapter=inv.target(name)
                    b=Binding(runner,target,adapter,inv,role=CONTRACTS[name].role)
                    b.site=rec['site']
                    tx=TextSession.select(name,b)
                    if prior:
                        prior.transfer_idle(tx,generation)
                    stamp=dict(service=identity['replica']['run'],owner='dcat-'+'b'*32,
                               generation=generation,action='enable')
                    for phase in ('drained','applied'):
                        tx.worker_step(phase,stamp,name,operation='on')
                    tower(x,grid_thw=[[1,1,len(x)]])
                    self.assertEqual(tx.worker_status()['readers'],0)
                    runner.model._process_image_input(x)
                    status=tx.worker_status()
                    self.assertIsNone(status['first_failure'])
                    self.assertEqual(status['readers'],1)
                    self.assertEqual(status['visual']['patches'],len(x))
                    for phase in ('drained','applied'):
                        tx.worker_step(phase,dict(stamp,action='disable'),name,operation='off')
                    self.assertTrue(tx.audit()['bytes_verified'])
                    self.assertTrue(torch.equal(base,runner.model._process_image_input(x)))
                    prior=tx
            with patch.object(tower,'prepare_encoder_metadata',lambda grid:None):
                self.assertFalse(inv.discovery([PATCH_CAST])[PATCH_CAST]['candidate_only'])
                with self.assertRaisesRegex(ValueError,'PATCH_BINDING_DRIFT'):
                    inv.target(PATCH_CAST)

    def test_source_is_diagnostic_but_actual_calls_are_still_required(self):
        for model in ('q4', 'v41'):
            runner, identity, _, path = self.rig(model)
            contract = CONTRACTS[PATCH_CAST]
            records = []
            for comment in (None, '# old', '# unrelated edit'):
                if comment:
                    path.write_text(comment, encoding='utf8')
                site, module, adapter = visual.candidate(runner, identity, contract.role)
                validate_group([site], [4], contract)
                self.assertNotIn('sources', site['dispatch'])
                self.assertEqual(set(site['upstream']['unverified']), set(SOURCES[model]))
                records.append(site)
            self.assertEqual(len({s['witness'] for s in records}), 1)
            self.assertEqual(len({next(iter(s['upstream']['measured'].values())) for s in records}), 3)
            obj = adapter(runner, module, None, contract)
            obj.attach()
            try:
                self.assertEqual(obj.report()['readers'], 0)
                x = torch.randn((2, 3, 2, 16, 16) if model == 'q4' else (2, 12))
                args = (x,) if model == 'q4' else (x, [[1, 2]], None, None)
                with torch.inference_mode():
                    runner.model._process_image_input(*args)
                self.assertEqual(obj.report()['readers'], 1)
            finally:
                obj.detach()
            self.assertEqual(site['operands'], adapter.operands(module))
            runner.prepare_inputs = runner._prepare_inputs = None
            with self.assertRaisesRegex(ValueError, 'PATCH_RUNNER'):
                visual.candidate(runner, identity, contract.role)

    def test_drift_in_the_required_call_layout_or_operator_is_not_a_warning(self):
        runner, _, tower, _ = self.rig('q4')
        conv = tower.patch_embed.proj
        for obj, key, value, error in (
                (Tower, 'forward', lambda self, x, unrelated: x, 'PATCH_CALL'),
                (conv, '_forward_method', conv._forward_conv, 'PATCH_CONV_LAYOUT'),
                (tower.patch_embed, 'patch_size', 8, 'PATCH_CONV_LAYOUT'),
                (torch.nn.functional, 'conv3d', None, 'PATCH_CONV_OPERATOR')):
            with self.subTest(key=key), patch.object(obj, key, value), self.assertRaisesRegex(ValueError, error):
                visual.inspect_tower(runner.model, 'q4')
        runner.model.second = conv
        with self.assertRaisesRegex(ValueError, 'PATCH_PROJECTION_ALIAS'):
            visual.inspect_tower(runner.model, 'q4')
        runner, _, tower, _ = self.rig('v41')
        with patch.object(nn.RMSNorm, 'forward', lambda self, x, more: x), self.assertRaisesRegex(ValueError, 'PATCH_CALL'):
            visual.inspect_tower(runner.model, 'v41')
        with patch.object(torch.nn.functional, 'linear', None), self.assertRaisesRegex(ValueError, 'PATCH_LINEAR_OPERATOR'):
            visual.inspect_tower(runner.model, 'v41')


class VisualAdmission(unittest.TestCase):
    def test_existing_and_new_names_are_independent(self):
        names = service_public_names()
        for key,symbol,row in (
            ('vision.compute_precision',PATCH_PRECISION,16),
            ('vision.input_quant',PATCH_CAST,32),
            ('vision.spatial_padding',PATCH_PADDING,17),
            ('vision.image_previous',PATCH_PREVIOUS,20),
        ):
            self.assertEqual(internal_name(key,names),symbol)
            self.assertEqual(names[key]['group'],'视觉')
            q,v = [describe(symbol,m) for m in ('q4','v41')]
            self.assertEqual(q['row'],row)
            self.assertEqual(q['consumer'],'visual.position_add')
            self.assertEqual(v['consumer'],'vision.blocks.0.norm1')
            with self.assertRaisesRegex(ValueError,'PATCH_PARAMETERS'):
                replace(CONTRACTS[symbol],gain=123)
        self.assertNotEqual(CONTRACTS[PATCH_PREVIOUS],CONTRACTS['b3.row20.input_buffer_swap'])

    def test_ordered_replicas(self):
        members = [6,3,7,2,4,1,5,0]
        for model in ('q4','v41'):
            spec = CONTRACTS[PATCH_CAST]
            route = dict(model=model,sources=SOURCES[model],group=members,
                         operation='conv3d' if model=='q4' else 'linear',
                         reader=spec.role.reader(model),images=3,reset='local_encoder_cache')
            parameters = dict(weight='a'*64,bias='b'*64)
            sites = [dict(dispatch=route,ownership=dict(layout='replicated_patch',rank=r,ordinal=i),
                          operands=parameters,replica=parameters) for i,r in enumerate(members)]
            validate_group(sites,members,spec)
            with self.assertRaisesRegex(ValueError,'PATCH_GROUP'):
                validate_group(sites[1:],members,spec)
            with self.assertRaisesRegex(ValueError,'SHARD_OR_REPLICA'):
                validate_group(sites[::-1],members,spec)
            other = copy.deepcopy(sites)
            other[-1]['replica']=dict(parameters,bias='c'*64)
            with self.assertRaisesRegex(ValueError,'SHARD_OR_REPLICA'):
                validate_group(other,members,spec)
            if model=='v41':
                validate_group(sites,members,CONTRACTS[PATCH_PRECISION])
                for name in (PATCH_PADDING,):
                    with self.assertRaisesRegex(ValueError,'CONV_REQUIRED'):
                        validate_group(sites,members,CONTRACTS[name])


class EncoderFence(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ids = (5,1)
        self.ctx = Transition('service',9,'owner',self.ids,False,True,False,'disable')
        self.state = dict(capacity=1024,free=1024,freeable=1024,
                          counts=dict(cached=0,freeable=0,freed=0,num_embeds_by_hash=0,
                                      request_cached_ids=0,request_hash_refs=0,reader_links=0))
        self.records = [dict(ok=True,**self.ctx.stamp(),stage='encoder_state',rank=r,
                             encoder=dict(caches=dict(encoder_outputs=0),request_inputs=0)) for r in self.ids]
        self.rpc = AsyncMock(return_value=self.records)
        self.engine = AsyncMock()
        self.engine.reset_encoder_cache.return_value = None

    async def run_stage(self,stage):
        return await encoder_fence(self.engine,self.rpc,self.ctx,'owned',stage,PATCH_CAST,'qkv')

    async def test_disabled_prefix_still_requires_encoder_proof(self):
        with patch('dcatpfi_tools.service_encoder.boundary',return_value=self.state) as inspect:
            self.assertFalse((await self.run_stage('drained'))['invalidated'])
            self.engine.reset_encoder_cache.assert_not_called()
            self.assertTrue((await self.run_stage('applied'))['invalidated'])
            self.engine.reset_encoder_cache.assert_awaited_once()
            self.engine.reset_prefix_cache.assert_not_called()
            self.engine.reset_mm_cache.assert_not_called()
            self.assertEqual(inspect.await_count,3)
            for call in inspect.await_args_list:
                self.assertEqual(call.args[1:],('encoder_inspect','owned'))

    async def test_tp2_replay_does_not_infer_no_readers_from_outputs(self):
        import visual_evidence
        self.ctx=replace(self.ctx,ranks=(0,1))
        for i,row in enumerate(self.records):
            row['rank']=i
        with patch('dcatpfi_tools.service_encoder.boundary',return_value=self.state):
            ev=dict(stamp=self.ctx.stamp(),drained=dict(encoder=await self.run_stage('drained')),
                    applied=dict(encoder=await self.run_stage('applied')))
        self.assertEqual(visual_evidence.encoder(dict(evidence=ev)),0)
        for stage,field in (('drained','workers'),('applied','before_workers'),('applied','workers')):
            original=ev[stage]['encoder'][field]
            ev[stage]['encoder'][field]=copy.deepcopy(original)
            ev[stage]['encoder'][field][1]['encoder']['request_inputs']=1
            with self.assertRaisesRegex(ValueError,'REQUEST_INPUTS'):
                visual_evidence.encoder(dict(evidence=ev))
            ev[stage]['encoder'][field]=original

    async def test_lost_pause_or_foreign_cache_does_not_reset(self):
        with patch('dcatpfi_tools.service_encoder.boundary',side_effect=RuntimeError('pause lost')):
            with self.assertRaisesRegex(RuntimeError,'pause lost'):
                await self.run_stage('applied')
            self.engine.reset_encoder_cache.assert_not_called()
            self.rpc.assert_not_called()

    async def test_refused_or_unconfirmed_reset(self):
        with patch('dcatpfi_tools.service_encoder.boundary',return_value=self.state):
            for result in (False,'true',1):
                self.engine.reset_encoder_cache.return_value = result
                with self.assertRaisesRegex(RuntimeError,'ENCODER_RESET_REFUSED'):
                    await self.run_stage('rolled_back')
            self.assertEqual(self.rpc.await_count,3)

    async def test_live_input_blocks_reset_without_releasing_it(self):
        self.records[-1]['encoder']['request_inputs']=1
        with patch('dcatpfi_tools.service_encoder.boundary',return_value=self.state):
            for stage in ('drained','applied','rolled_back'):
                with self.subTest(stage=stage), self.assertRaisesRegex(ValueError,'REQUEST_INPUTS'):
                    await self.run_stage(stage)
                self.engine.reset_encoder_cache.assert_not_called()
        self.assertEqual(self.records[-1]['encoder']['request_inputs'],1)

    async def test_pre_and_post_proofs_are_independent(self):
        for stage in ('applied','rolled_back'):
            for phase in ('pending','finished'):
                state = copy.deepcopy(self.state)
                state['counts'].update(cached=1,freeable=1,num_embeds_by_hash=1)
                state['free']-=3
                prior,after = copy.deepcopy(self.records),copy.deepcopy(self.records)
                prior[0]['encoder']['caches']['encoder_outputs']=1
                after[-1]['encoder']['request_inputs']=int(phase=='pending')
                self.rpc.side_effect=[prior,after]
                self.engine.reset_mock()
                with patch('dcatpfi_tools.service_encoder.boundary',side_effect=[state,self.state]):
                    if phase=='pending':
                        with self.assertRaisesRegex(ValueError,'REQUEST_INPUTS'):
                            await self.run_stage(stage)
                    else:
                        report = await self.run_stage(stage)
                        self.assertEqual(report['before_workers'],prior)
                        self.assertEqual(report['workers'],after)
                self.engine.reset_encoder_cache.assert_awaited_once()
                self.engine.reset_mm_cache.assert_not_called()

    async def test_scheduler_reader_blocks_prewrite_even_for_empty_outputs(self):
        for key in ('request_hash_refs','request_cached_ids','reader_links'):
            with patch.dict(self.state['counts'],{key:1}), patch(
                    'dcatpfi_tools.service_encoder.boundary',return_value=self.state):
                with self.assertRaisesRegex(ValueError,'SCHEDULER_READERS'):
                    await self.run_stage('drained')
        self.engine.reset_encoder_cache.assert_not_called()

    async def test_stamp_and_stale_cache(self):
        with patch('dcatpfi_tools.service_encoder.boundary',return_value=self.state):
            self.records[1]['generation'] = 8
            with self.assertRaisesRegex(RuntimeError,'STALE_ENCODER'):
                await self.run_stage('applied')
            self.records[1]['generation'] = 9
            self.records[0]['encoder']['caches']['encoder_outputs'] = 1
            with self.assertRaisesRegex(ValueError,'WORKER_STALE'):
                await self.run_stage('applied')
