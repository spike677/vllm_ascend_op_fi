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

    def test_package(self):
        import json
        for slot in ['v4','v41']:
            _,files=build(slot,'more-test')
            self.assertIn('more_probe.More',json.loads(files['launch.json']))
            self.assertIn(b'RECOVERY_DRIFT',files['run_window.py'])
