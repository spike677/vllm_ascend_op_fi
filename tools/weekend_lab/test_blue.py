import unittest,json,hashlib
from lab_registry import verify
from prepare_roles import build
from prepare import sample,plan,ROOT
from lab_sampler import FILES

class TestPackage(unittest.TestCase):
    def test_dedicated(self):
        self.assertRaises(ValueError,verify,None,{},'','')
        for model in ('v2lite','glm'):
            for profile in ('026','qwen4'):
                f=build(model,profile,'dcat-blue-test')
                j=json.loads(f['plan.json'])
                self.assertGreaterEqual(len({r['role'] for r in j['rows']}),5)
                self.assertIn(b'--blue-force-trial',f['launch.sh'])
                self.assertFalse(j['qualification_granted'])
                self.assertRaises(ValueError,verify,j['mode'],j,'bad',j['image'])
                j['rows'][0]['state']='EXPECTED_OPEN'
                self.assertRaises(ValueError,verify,j['mode'],j,j['config_sha256'],j['image'])
    def test_holdout(self):
        f=build('qwen2','026','dcat-blue-test')
        j=json.loads(f['plan.json'])
        self.assertEqual(len(j['rows']),67)
        self.assertIn(b'--blue-holdout',f['launch.sh'])
        self.assertNotIn(b'--blue-force-trial',f['launch.sh'])
        self.assertIn(b'Qwen2.5-7B-Instruct:/model:ro',f['launch.json'])
    def test_inputs(self):
        for f in (sample('dcat-blue-test'),plan('dcat-blue-test','w69')):
            for k,v in f.items():
                if k.endswith('.py'):compile(v,k,'exec')
            self.assertIn(b'DCAT_B3_PORT=19632',f['launch.sh'])
            self.assertEqual([s for s in json.loads(f['launch.json']) if s.startswith('/dev/davinci') and s[-1].isdigit()],['/dev/davinci2','/dev/davinci5'])
    def test_sampling_sources(self):
        for k,v in FILES.items():
            path=ROOT.parents[1]/'.codex-tmp/p3-static-src-20261210/qwen4'/k
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),v)
if __name__=='__main__':unittest.main()
