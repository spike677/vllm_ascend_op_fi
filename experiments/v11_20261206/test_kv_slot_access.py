import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import torch
from fault_injection.b3 import kv_slot_access as access
from fault_injection.b3.storage import SlotLedger


def combined():
    # Four kernel blocks; K, V, then padding in each physical block.
    raw = torch.arange(4 * 48, dtype=torch.float32).to(torch.bfloat16)
    key = raw.as_strided((4, 4, 2, 2), (48, 4, 2, 1))
    value = raw.as_strided(key.shape, key.stride(), 16)
    return raw, key, value


def notice():
    return dict(request_id='r', request_generation=3, group_id=0,
        pages=[[0, 0], [0, 1]], allocation_block_size=8)


class Tests(unittest.TestCase):
    def test_cross_kernel_blocks_restore_without_touching_value_or_padding(self):
        raw, key, value = combined(); before = raw.clone()
        slots = [3, 4, 7, 8, 15]; index = torch.tensor(slots)
        ledger = SlotLedger(4096); n = notice()
        ledger.capture('key', key, slots, n, torch.tensor(True))
        access.write(key, index, torch.full((5, 2, 2), -99, dtype=key.dtype))
        changed = raw.clone()
        # Deliberate legitimate V and padding updates must survive K recovery.
        value[1, 0].fill_(17); raw[40] = 23
        ledger.consumed('key', 'r'); proofs = ledger.release(n)
        expected = before.clone(); expected[64:68] = 17; expected[40] = 23
        self.assertTrue(torch.equal(raw.view(torch.int16), expected.view(torch.int16)))
        self.assertFalse(torch.equal(changed, before))
        self.assertEqual(ledger.bytes, 0); self.assertEqual(ledger.entries, {})
        self.assertEqual(proofs[0]['before_sha256'], proofs[0]['restored_sha256'])

    def test_unproven_mapping_and_generation_never_restore(self):
        for failure in ('mapping', 'generation', 'ownership', 'consumer'):
            with self.subTest(failure=failure):
                raw, key, _ = combined(); ledger = SlotLedger(4096); n = notice()
                ledger.capture('key', key, [8], n, torch.tensor(failure != 'mapping'))
                access.write(key, torch.tensor([8]), torch.zeros((1, 2, 2), dtype=key.dtype))
                before = raw.clone()
                if failure != 'consumer': ledger.consumed('key', 'r')
                if failure == 'generation': n['request_generation'] += 1
                if failure == 'ownership': n['pages'] = [[0, 0]]
                with self.assertRaises(RuntimeError): ledger.release(n)
                self.assertTrue(torch.equal(raw, before))

    def test_single_slot_is_real_storage_and_bounds_are_strict(self):
        raw, key, value = combined(); before = raw.clone()
        row = access.slot_view(value, 5)
        self.assertEqual(row.data_ptr(), value[1, 1].data_ptr())
        row.fill_(-7)
        expected = before.clone(); expected[68:72] = -7
        self.assertTrue(torch.equal(raw, expected))
        for bad in (-1, 16, True, 1.0):
            with self.assertRaisesRegex(ValueError, 'SLOT_OUT_OF_RANGE'):
                access.slot_view(value, bad)
        with self.assertRaisesRegex(ValueError, 'STRIDE'):
            access.slot_view(value.transpose(2, 3), 0)

    def test_dense_path_unchanged(self):
        cache = torch.arange(64).to(torch.bfloat16).reshape(4, 4, 2, 2)
        before = cache.clone(); index = torch.tensor([0, 7, 15])
        ledger = SlotLedger(4096); n = notice()
        ledger.capture('key', cache, index.tolist(), n, torch.tensor(True))
        access.write(cache, index, torch.zeros((3, 2, 2), dtype=cache.dtype))
        ledger.consumed('key', 'r'); ledger.release(n)
        self.assertTrue(torch.equal(cache, before))

    def test_invalid_layouts_and_allocation_ratio_rejected(self):
        raw, key, _ = combined()
        for bad in (key.transpose(2, 3), key[:, :, :1, :].expand(-1, -1, 2, -1), key.float()):
            with self.assertRaises(ValueError): access.validate(bad)
        n = notice(); n['allocation_block_size'] = 3
        with self.assertRaisesRegex(ValueError, 'BLOCK_RATIO'):
            SlotLedger(4096).capture('key', key, [0], n, torch.tensor(True))

    def test_live_source_and_pair_are_required(self):
        raw, key, value = combined()
        runner_cls = type('Runner', (), {'__module__': 'vllm_ascend.worker.v2.model_runner'})
        runtime = SimpleNamespace(runner=runner_cls(), recipe={'name': 'b3.row14.key_integer_quant.token_post'})
        impl = SimpleNamespace(key_cache=key, value_cache=value, use_bnsd_kv_cache=False)
        module = SimpleNamespace(impl=impl, kv_cache=(key, value))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'source.py'; path.write_bytes(b'reviewed test fixture')
            with patch.dict('sys.modules', {'vllm_ascend.worker.v2.attn_utils': SimpleNamespace(__file__=str(path))}), \
                 patch.object(access, 'SOURCE_SHA', hashlib.sha256(path.read_bytes()).hexdigest()):
                self.assertEqual(access.bind_strided(runtime, module)['stride'], [48, 4, 2, 1])
                module.kv_cache = (key.clone(), value)
                with self.assertRaisesRegex(ValueError, 'LIVE_BINDING'): access.bind_strided(runtime, module)
                module.kv_cache = (key, value); path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'SOURCE_UNREVIEWED'): access.bind_strided(runtime, module)


if __name__ == '__main__': unittest.main()
