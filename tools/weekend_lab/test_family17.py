import hashlib,json,unittest,torch
from test_more14 import extract
from family_1214 import build
from quant17 import LOCK,MS,project

class Families(unittest.TestCase):
    def test_plans(self):
        self.check_models(('glm52','glm53','m3','m31','v4','v41'))
    def test_kimi(self):
        self.check_models(('k3','k31'))
    def check_models(self,keys):
        for key in keys:
            name,f=build(key,'family-r1')
            self.assertIn(name,json.loads(f['launch.json']))
            self.assertIn(b'buffer17.Buffer',f['launch.json'])
            self.assertIn(b"r['output']==r['ref']==o['ref']",f['run_window.py'])
            if key in LOCK:
                p=json.loads(f['mapping.json'])
                self.assertTrue(all(x['moe']==bool(x['experts']) for x in p['layers']))
                self.assertEqual(json.loads(f['launch.json']).count('--quantization'),1)
                if key=='k31':
                    c=json.loads(f['config.json'])
                    self.assertEqual(c['model_type'],'kimi_k31')
                    self.assertEqual(c['text_config']['dsa_config']['dsa_layers'],[3])
                    self.assertEqual(p['layers'][-1]['attention'],'DSA')
                if key in ('m31','k3','k31'):
                    self.assertTrue(any('W4A8_DYNAMIC' in x['weights'] for x in p['layers']))
    def test_transfer(self):
        env=dict(torch=torch,hashlib=hashlib)
        extract('buffer17.py','def digest','class Buffer',env)
        x=torch.randn(64,144)
        before=x.clone()
        def run(live,fail=False):
            ev=dict(calls=0,reads=0,lease=0)
            def base():
                if fail:raise RuntimeError("consumer")
                return torch.nn.functional.rms_norm(x,(144,))
            try:env['transfer'](ev,base,x,live,lambda:None)
            finally:
                self.assertEqual(ev['lease'],0)
                self.assertTrue(torch.equal(x,before))
            return ev
        self.assertNotEqual(run(False)['output'],run(False)['ref'])
        self.assertEqual(run(True)['output'],run(True)['ref'])
        with self.assertRaisesRegex(RuntimeError,'consumer'):run(True,True)
        x=before[:2]
        before=x.clone()
        self.assertEqual(run(True)['reads'],0)
