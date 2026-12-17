import copy
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, patch

from dcatpfi_tools.b3_public_names import service_public_names, internal_name
from dcatpfi_tools.service_encoder import encoder_fence
from dcatpfi_tools.service_transition_evidence import Transition
from fault_injection.b3.service_catalogue import (
    CONTRACTS, PATCH_PRECISION, PATCH_CAST, PATCH_PADDING, PATCH_PREVIOUS, describe,
)
from fault_injection.b3.service_visual_site import SOURCES, validate_group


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
                for name in (PATCH_PRECISION,PATCH_PADDING):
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
