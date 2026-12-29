"""Live operands only. No device, grant or model calls."""
from dataclasses import asdict
from hashlib import sha256
from unittest.mock import patch
import unittest

import torch

from fault_injection.b3.service_persistent_write import Offset, inspect_codes, linear_target
from fault_injection.b3.service_projection import PROJECTIONS
from fault_injection.b3.service_projection_snapshots import SnapshotSet
from fault_injection.b3.storage import Snapshot
from fault_injection.b3.service_expert_encoding import scale_words
from test_expert_w13 import build


class NoSavedInput(unittest.TestCase):
    def test_signed_bytes_saturation_and_boundaries(self):
        gain = next(x.gain for x in PROJECTIONS.values() if x.mode == 'weight')
        spec = Offset(8, gain)
        src = torch.arange(-128,128,dtype=torch.int8).repeat(257)
        expected = bytes(min(x + gain,127) & 255 for x in range(-128,128)) * 257
        digest = sha256(src.numpy()).hexdigest()
        with patch.object(Snapshot, '__init__', side_effect=AssertionError), \
             patch.object(SnapshotSet, 'capture', side_effect=AssertionError):
            a = inspect_codes(src, spec)
            b = inspect_codes(src, spec, block_bytes=257)
        self.assertEqual(a.target, sha256(expected).hexdigest())
        self.assertEqual(a.before, digest)
        self.assertEqual(digest, sha256(src.numpy()).hexdigest())
        self.assertEqual(a.changed,255*257)
        self.assertEqual(a.eligible,len(src))
        self.assertEqual(a.largest_block,65536)
        self.assertEqual(dict(asdict(a),largest_block=257),asdict(b))
        self.assertFalse(any(isinstance(v,(torch.Tensor,bytes)) for v in vars(a).values()))

    def test_uneven_nibble_masks(self):
        values = torch.arange(256,dtype=torch.uint8)
        lanes = torch.tensor([(i%3==0,i%4!=0) for i in range(256)],dtype=torch.bool)
        def signed(x):
            return x-16 if x >= 8 else x
        for gain in (1,6,15):
            out=bytearray()
            changed=0
            for code in range(256):
                pair=[]
                for j in (0,1):
                    nibble=(code>>(j*4))&15
                    value=min(7,signed(nibble)+gain)&15 if lanes[code,j] else nibble
                    changed+=int(value!=nibble)
                    pair.append(value)
                out.append(pair[0] + 16*pair[1])
            spec=Offset(4,gain)
            a=inspect_codes(values,spec,lanes=lanes,block_bytes=13)
            self.assertEqual(a.changed,changed)
            self.assertEqual(a.eligible,int(lanes.sum()))
            self.assertEqual(a.target,sha256(out).hexdigest())
            self.assertEqual(a.selected,sha256(lanes.numpy()).hexdigest())
            self.assertEqual(a.before,sha256(bytes(range(256))).hexdigest())
            b=inspect_codes(values,spec,lanes=lanes)
            self.assertEqual(a.target,b.target)
            self.assertEqual(a.selected,b.selected)

    def test_explicit_encoding_and_scope(self):
        for args in ((4,96),(4,16),(4,0),(4,1.0),(8,96.0),(8,True),(3,4),(8.0,5)):
            with self.assertRaises(ValueError):
                Offset(*args)
        t=torch.tensor([0x77],dtype=torch.uint8)
        spec=Offset(4,3)
        low=torch.tensor([[True,False]])
        a,b=[inspect_codes(t,spec,lanes=mask) for mask in (low,~low)]
        self.assertEqual(a.changed,0)
        self.assertEqual(a.before,b.target)
        self.assertNotEqual(a.selected,b.selected)
        for bad in (dict(block_bytes=0),dict(block_bytes=65537),dict(block_bytes=True),
                    dict(lanes=low.long()),dict(lanes=low[0]),dict(lanes=low & False)):
            with self.assertRaises(ValueError):
                inspect_codes(t,spec,**bad)
        for wrong in (t.int(),t.to(torch.int8),torch.empty(0,dtype=torch.uint8)):
            with self.assertRaises(ValueError):
                inspect_codes(wrong,spec)
        with self.assertRaises(ValueError):
            inspect_codes(t.view(torch.int8),Offset(8,96),lanes=low)

    def test_linear_peak_and_copy_validation(self):
        x=torch.tensor([1,3.125],dtype=torch.bfloat16)
        y=x.float()
        target=linear_target(x,y,gain=1.3)
        self.assertTrue(torch.equal(target.float(),torch.full_like(x,4.0625).float()))
        self.assertTrue(torch.equal(x.float(),y))
        with self.assertRaisesRegex(ValueError,'QMM_SCALE_FP32'):
            linear_target(x,y+1,gain=1.3)
        with self.assertRaisesRegex(ValueError,'QMM_SCALE_TYPE'):
            linear_target(scale_words(y),None,gain=2)
        with self.assertRaisesRegex(ValueError,'QMM_SCALE_REPLACEMENT'):
            linear_target(torch.tensor([float('inf')]),None,gain=2)

    def test_w13_peaks_read_live_and_reject_drift(self):
        from fault_injection.b3.service_expert_w13 import PairScale
        binding,module,values=build(0)
        spec=next(x for x in PROJECTIONS.values() if x.mode=='weight_scale')
        pair=PairScale(module,spec)
        pair.prepare()
        snapshot,=pair.prepared
        # Mutating a disposable fixture's undo bytes must never drive arithmetic.
        snapshot.saved.zero_()
        self.assertTrue(torch.equal(pair.local(),values.reshape(2,2,-1).amax(-1)))
        module.w13_weight_scale.copy_(scale_words(values+1))
        with self.assertRaisesRegex(ValueError,'GROUP_W13_SOURCE_DRIFT'):
            pair.local()

class WholeAllocation(unittest.TestCase):
    def test_complete_codebook_at_every_gain_and_unaligned_tail(self):
        from fault_injection.b3.service_persistent_write import _whole
        raw=bytes(range(256))*2+b'\x77\x07\x70'
        for bits in (4,8):
            for gain in range(1,1<<bits):
                spec=Offset(bits,gain)
                codes=torch.tensor(list(raw),dtype=torch.uint8)
                if bits==8:
                    codes=codes.view(torch.int8)
                expected=inspect_codes(codes,spec,block_bytes=257)
                self.assertEqual(_whole([raw[:257],raw[257:514],raw[514:]],spec,len(raw)),expected)
        for blocks,size in [([raw],len(raw)+1),([raw],1),([bytes(65537)],65537),([b''],0)]:
            with self.assertRaisesRegex(ValueError,'QMM_CODE_'):
                _whole(blocks,Offset(4,6),size)
