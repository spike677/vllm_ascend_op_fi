"""Allocator layout and source admission, plus the unchanged release protocol."""
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from demoncat.runtime.vllm_ascend.worker_extension import b3_kv_framework as adapter
from demoncat.runtime.vllm_ascend.worker_extension.persistent_kv_release import KVReleaseBarrier


def spec(name='FullAttentionSpec', size=896):
    return type(name, (), {'block_size': size})()


class FrameworkTests(unittest.TestCase):
    def test_new_group_uses_allocator_size_and_actual_layers(self):
        groups = [NS(layer_names=['gdn'], kv_cache_specs={'gdn': spec('MambaSpec')}),
                  NS(layer_names=['k0', 'k1'], kv_cache_specs={'k0': spec(), 'k1': spec()})]
        with patch.dict(os.environ, DCAT_IMAGE_DIGEST=adapter.NEW_IMAGE):
            self.assertEqual(adapter.full_attention_group(groups), (1, ['k0', 'k1'], 896))
            groups[1].kv_cache_specs['k1'].block_size = 128
            with self.assertRaisesRegex(RuntimeError, 'BLOCK_SIZE_MISMATCH'):
                adapter.full_attention_group(groups)

    def test_legacy_single_and_uniform_groups_remain_supported(self):
        with patch.dict(os.environ, DCAT_IMAGE_DIGEST=adapter.OLD_IMAGE):
            group = NS(layer_names=['k0'], kv_cache_spec=spec(size=128))
            self.assertEqual(adapter.full_attention_group([group]), (0, ['k0'], 128))
            group.kv_cache_spec = type('UniformTypeKVCacheSpecs', (), {'kv_cache_specs': {'k0': spec(size=128)}})()
            self.assertEqual(adapter.full_attention_group([group]), (0, ['k0'], 128))

    def test_missing_layer_extra_group_and_unknown_image_refuse(self):
        with patch.dict(os.environ, DCAT_IMAGE_DIGEST=adapter.NEW_IMAGE):
            group = NS(layer_names=['k0'], kv_cache_specs={'k1': spec()})
            with self.assertRaisesRegex(RuntimeError, 'LAYER_SPEC_MISMATCH'):
                adapter.full_attention_group([group])
            group.kv_cache_specs = {'k0': spec()}
            with self.assertRaisesRegex(RuntimeError, 'SINGLE_FULL_ATTENTION'):
                adapter.full_attention_group([group, group])
        with patch.dict(os.environ, DCAT_IMAGE_DIGEST='unreviewed'):
            with self.assertRaisesRegex(RuntimeError, 'IMAGE_UNREVIEWED'):
                adapter.full_attention_group([])

    def test_source_bytes_required_for_all_three_control_boundaries(self):
        engine = NS(step=lambda: None, scheduler=NS(_free_request_blocks=lambda: None,
                    kv_cache_manager=NS(free=lambda: None)))
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'framework.py';source.write_bytes(b'reviewed source')
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch.object(adapter, 'expected_sources', return_value=dict.fromkeys(('step', 'free_request', 'free'), digest)), \
                 patch.object(adapter.inspect, 'getsourcefile', return_value=str(source)):
                self.assertEqual(set(adapter.verify_sources(engine)), {'step', 'free_request', 'free'})
                source.write_bytes(b'changed source')
                with self.assertRaisesRegex(RuntimeError, 'SOURCE_CHANGED'):
                    adapter.verify_sources(engine)

    def test_restoration_ack_precedes_free_and_one_refused_rank_blocks_allocator(self):
        trace=[]
        class Manager:
            def get_blocks(self, rid):return NS(blocks=([], [NS(block_id=4, ref_cnt=1, is_null=False)]))
            def free(self, request):trace.append('allocator_free')
            def pop_blocks_for_free(self, request):trace.append('allocator_pop')
        class Executor:
            def execute_model(self, output):trace.append('execute')
        request=NS(request_id='request')
        engine=NS(async_scheduling=False, batch_queue=None, model_executor=Executor(),
            scheduler=NS(requests={'request':request}, kv_cache_manager=Manager()),
            vllm_config=NS(cache_config=NS(enable_prefix_caching=False), kv_transfer_config=None,
                ec_transfer_config=None, speculative_config=None, parallel_config=NS(pipeline_parallel_size=1)))
        failed=[True]
        def notify(action, payload):
            trace.append(action)
            return [dict(rank=r, sequence=payload['sequence'], request_id=payload['request_id'],
                request_generation=payload['request_generation'], acknowledged=True,
                device_readers_complete=True, bytes_restored=not (action=='before_free' and r==1 and failed[0]),
                request_leases=0) for r in range(2)]
        barrier=KVReleaseBarrier(engine, notify=notify, world_size=2, group_ids=(1,), source_check=lambda e:{})
        barrier.install();engine.model_executor.execute_model(NS(num_scheduled_tokens={'request':1}))
        with self.assertRaisesRegex(RuntimeError, 'RESTORE_NOT_PROVEN'):
            engine.scheduler.kv_cache_manager.free(request)
        self.assertNotIn('allocator_free', trace)
        failed[0]=False;engine.scheduler.kv_cache_manager.free(request)
        self.assertEqual(trace[-2:], ['before_free','allocator_free'])
        self.assertFalse(barrier.tickets);barrier.close()


if __name__ == '__main__':unittest.main()
