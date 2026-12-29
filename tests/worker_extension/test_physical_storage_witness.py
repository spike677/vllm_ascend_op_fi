import ctypes,sys,unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageWitness

class Copy:
    def __call__(self,dst,maximum,src,size,kind):
        assert kind==2 and maximum==size
        ctypes.memmove(dst,src,size);return 0

class PhysicalWitnessTests(unittest.TestCase):
    def setup_witness(self):
        self.buffer=ctypes.create_string_buffer(b'abcdPAD!');address=ctypes.addressof(self.buffer)
        storage=NS(data_ptr=lambda:address,nbytes=lambda:8)
        self.tensor=NS(device=NS(type='npu'),requires_grad=False,storage_offset=lambda:0,
            data_ptr=lambda:address,untyped_storage=lambda:storage,element_size=lambda:1,numel=lambda:4)
        self.stream=NS(synchronize=lambda:None);self.key=['same']
        fake=NS(get_storage_size=lambda t:8,get_npu_format=lambda t:29)
        for p in (patch.dict(sys.modules,torch_npu=fake),patch.object(torch,'npu',NS(current_stream=lambda:self.stream),create=True),
            patch('demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness.identity',side_effect=lambda t:tuple(self.key)),patch('demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness.ctypes.CDLL',return_value=NS(aclrtMemcpy=Copy()))):
            p.start();self.addCleanup(p.stop)
        return PhysicalStorageWitness(self.tensor,maximum_bytes=8)
    def test_padding_is_checked_without_any_write_function(self):
        witness=self.setup_witness();self.assertEqual(witness.restored()['bytes'],8)
        self.buffer[7]=b'?'
        with self.assertRaisesRegex(RuntimeError,'BYTES_NOT_RESTORED'):witness.restored()
        self.assertEqual(self.buffer[7],b'?')
    def test_budget_and_object_reuse_refuse(self):
        witness=self.setup_witness()
        with self.assertRaisesRegex(ValueError,'BUDGET'):PhysicalStorageWitness(self.tensor,maximum_bytes=7)
        self.key[0]='new allocation'
        with self.assertRaisesRegex(RuntimeError,'OBJECT_OR_STREAM_CHANGED'):witness.read()

    def test_stream_digest_without_snapshot_or_ignoring_padding(self):
        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageReader
        witness=self.setup_witness()
        reader=PhysicalStorageReader(self.tensor,maximum_bytes=8)
        self.assertFalse(hasattr(reader,'before'))
        self.assertEqual(list(reader.chunks(block_bytes=3)),[b'abc',b'dPA',b'D!'])
        self.assertEqual(reader.digest(),witness.before_sha256)
        self.buffer[7]=b'?'
        self.assertNotEqual(reader.digest(),witness.before_sha256)
        for bad in (0,-1,False,1.5,(1<<20)+1):
            with self.assertRaisesRegex(ValueError,'BLOCK'):
                list(reader.chunks(block_bytes=bad))
        for start,n in ((-1,1),(0,9),(8,1),(True,1)):
            with self.assertRaisesRegex(ValueError,'RANGE'):
                reader._copy_to_host(start,n)
        gen=reader.chunks(block_bytes=4)
        self.assertEqual(next(gen),b'abcd')
        self.key[0]='replaced'
        with self.assertRaisesRegex(RuntimeError,'OBJECT_OR_STREAM_CHANGED'):
            next(gen)
