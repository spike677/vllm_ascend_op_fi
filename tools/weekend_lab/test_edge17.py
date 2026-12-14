import json,unittest,hashlib
import torch
from types import SimpleNamespace as NS
from test_more14 import extract
from qboundary_1214 import build as qbuild
from dsedge_1214 import build as dbuild

class Edge(unittest.TestCase):
    def test_qwin(self):
        _,files,_=qbuild('q4','qboundary-r1')
        run=files['run_window.py'].decode()
        p=json.loads(files['qkv-site.json'])
        self.assertEqual(p['observe_only'],p['rows'])
        self.assertEqual(p['check_boundaries'],[128,512,2304])
        self.assertIn("for stage in ['observe']:",run)
        self.assertNotIn("'observe','inject'",run)
        self.assertIn("if mode==33:",files['qkv17.py'].decode())
    def test_dummy(self):
        _,files=dbuild('v41','dsedge-r1')
        self.assertIn(hashlib.sha256(files['ds_edge17.py']).hexdigest().encode(),files['routing_probe.py'])
        self.assertIn(b"else ('observe',)",files['run_window.py'])
        self.assertEqual(json.loads(files['launch.json']).count('8192'),2)
        self.assertTrue(json.loads(files['fixture.json'])['dummy_only'])
        self.assertIn(b"load_format)=='dummy'",files['routing_probe.py'])
        self.assertEqual(json.loads(files['quant_model_description.json'])['layers.3.ffn.shared_experts.w1.weight'],'W8A8_DYNAMIC')
    def test_private(self):
        env=dict(torch=torch,torch_npu=NS(get_npu_format=lambda v:2))
        extract('ds_edge17.py','def weights_like','def shared',env)
        w=torch.zeros((128,64),dtype=torch.int8)
        make=env['weights_like']
        self.assertTrue(torch.equal(make(w,173),make(w,173)))
        self.assertFalse(torch.equal(make(w,173),make(w,179)))
        self.assertEqual(w.count_nonzero().item(),0)
        with self.assertRaises(AssertionError):make(w.float(),1)
        with self.assertRaises(AssertionError):make(w[0],1)
if __name__=='__main__':unittest.main()
