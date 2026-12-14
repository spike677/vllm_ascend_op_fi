import unittest,torch
from more_1214 import build,D
from dcatpfi_tools.address_ranges import overlap

def extract(filename,start,end,env):
    code=(D/filename).read_text().split(start,1)[1].split(end,1)[0]
    exec(start+code,env)

class LocalTrial(unittest.TestCase):
    def test_noise(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        env=dict(torch=torch,TorchDispatchMode=TorchDispatchMode,overlap=overlap)
        extract('projection_probe.py','def same','class Projection',env)
        extract('more_probe.py','class Noise','class More',env)
        for inject in [True,False]:
            for clone in [False,True]:
                probs=torch.ones(1,16)
                record=dict(consumers=[],calls=0,reads=0,changed=0,writes=0)
                with env['Noise'](probs,record,inject):
                    q=torch.empty_like(probs)
                    q[0].exponential_(generator=torch.Generator().manual_seed(42))
                    probs.div_(q.clone() if clone else q)
                expected=q.clone()
                if inject and not clone:expected[:,1::2]*=65536
                self.assertTrue(torch.equal(probs,torch.ones_like(probs).div_(expected)))
                self.assertEqual(record['reads'],int(not clone))
                self.assertEqual(record['changed'],8 if inject and not clone else 0)

    def test_nz(self):
        import ctypes,hashlib
        from types import SimpleNamespace as Box
        from fault_injection.b3.primitives import weight_requant
        env={'torch':torch,'hashlib':hashlib}
        extract('more_probe.py','def nz_requant','class More',env)
        tensor=torch.arange(1280*4096,dtype=torch.int32).to(torch.int8).reshape(1280,4096)
        size=tensor.numel()
        old=tensor.numpy().tobytes()
        witness=Box(format=29,read=lambda:tensor.numpy().tobytes(),
                    stream=Box(synchronize=lambda:None))
        def copy(dst,cap,src,n,direction):
            self.assertEqual((dst,cap,n,direction),(tensor.data_ptr(),size,size,1))
            tensor.copy_(torch.frombuffer(bytearray(ctypes.string_at(src,n)),dtype=torch.int8).view_as(tensor))
            return 0
        witness.copy=copy
        snap=Box(tensor=tensor,storage=tensor.untyped_storage(),witness=witness,saved=old,size=size+1)
        with self.assertRaises(AssertionError):env['nz_requant'](snap,weight_requant)
        snap.size=size
        witness.format=2
        with self.assertRaises(AssertionError):env['nz_requant'](snap,weight_requant)
        witness.format=29
        with self.assertRaises(AssertionError):env['nz_requant'](snap,lambda x:x.roll(1))
        snap.tensor=tensor.view(torch.uint8)
        with self.assertRaises(AssertionError):env['nz_requant'](snap,weight_requant)
        snap.tensor=tensor
        self.assertEqual(witness.read(),old)
        with self.assertRaises(AssertionError):env['nz_requant'](snap,lambda x:x)
        count,sha=env['nz_requant'](snap,weight_requant)
        self.assertEqual(count,size*255//256)
        self.assertEqual(sha,hashlib.sha256(witness.read()).hexdigest())

    def test_package(self):
        import json
        for slot in ['v4','v41']:
            _,files=build(slot,'more-test')
            self.assertIn('more_probe.More',json.loads(files['launch.json']))
            self.assertIn(b'RECOVERY_DRIFT',files['run_window.py'])
