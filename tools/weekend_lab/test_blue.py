import unittest,json,hashlib
from lab_registry import verify
from prepare_roles import build
from prepare import sample,plan,ROOT
from lab_sampler import FILES

class TestPackage(unittest.TestCase):
    def test_role_receipt(self):
        from role_trials import receipt_code
        x=dict(exit_code=4,ranks=[dict(rank=i,ok=False,code='B3_WEIGHT_LAYOUT') for i in (0,1)])
        self.assertIn('B3_WEIGHT_LAYOUT',receipt_code(x))
        x['ranks'].pop()
        self.assertEqual(receipt_code(x),'MISSING_CONTROL_CODE')
        self.assertEqual(receipt_code(dict(exit_code=0,code='P3_ROLE_VALIDATED')),'P3_ROLE_VALIDATED')
    def test_join(self):
        from score_extension import joined,diagnose
        rows=[dict(internal_name=str(i),state='EXPECTED_CLOSED') for i in range(4)]
        results=[dict(internal_name=str(i),prediction='EXPECTED_CLOSED',outcome=s,applied=1,consumed=1,changed=True,reset=True)
                 for i,s in enumerate(['PASSED','FAILED','REFUSED_BEFORE_ARM'])]
        observations=joined(rows,[dict(rows=results)])
        self.assertEqual(diagnose(observations),dict(diagnostic_denominator=2,false_refusals=['0'],
            failed_after_hit=['1'],armed_no_write=[],stopped_before_write=['2'],incomplete=['3']))
        with self.assertRaises(AssertionError):joined(rows,[dict(rows=results)]*2)
    def test_holdout_score(self):
        from score_extension import aggregate
        v=aggregate()['qwen2-026']
        self.assertEqual(v['assessment']['correct'],32)
        self.assertEqual(v['assessment']['denominator'],37)
        self.assertEqual(v['assessment']['excluded_shared_refusals'],26)
        self.assertEqual(v['assessment']['causes'],{'knowledge':4,'implementation':1})
        self.assertEqual(len(v['rows']),67)
    def test_no_credit_for_no_write(self):
        from score_extension import diagnose
        d=diagnose([dict(internal_name='a',prediction='EXPECTED_CLOSED',outcome='FAILED',applied=0,clean_audit_and_output=True)])
        self.assertEqual(d['armed_no_write'],['a'])
        self.assertEqual(d['diagnostic_denominator'],0)
    def test_tampered_control(self):
        from review_q4 import check_steps
        from archive import BASE
        path=BASE/'dcat-blue-q4-1212-s1/control-events.json'
        if not path.exists():self.skipTest('private control trace not mounted')
        events=json.loads(path.read_bytes())[0]['events']
        check_steps(events)
        next(x for x in events if x['kind']=='gbsa')['slots'][0]+=1
        with self.assertRaises(AssertionError):check_steps(events)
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
    def test_indexer(self):
        from archive import BASE
        from review_q4 import check_steps
        path=BASE/'dcat-blue-q4-1212-s2/control-events.json'
        if not path.exists():self.skipTest('private index trace not mounted')
        for field in ['raw_slots','compressed_slots']:
            events=json.loads(path.read_bytes())[0]['events']
            check_steps(events)
            next(e for e in events if e['kind']=='index_write')[field][-2]+=1
            self.assertRaises(AssertionError,check_steps,events)
    def test_dispatcher(self):
        import ast,types,sys,inspect
        from unittest.mock import patch
        from lab_sampler import resolve
        path=ROOT.parents[1]/'.codex-tmp/p3-static-src-20261210/qwen4/vllm/triton_utils/dispatcher.py'
        module=types.ModuleType('vllm.triton_utils.dispatcher')
        module.__file__=str(path)
        tree=ast.parse(path.read_bytes())
        tree.body=[x for x in tree.body if getattr(x,'name','') in ('KernelOverride','_kernel_arg_names')]
        module.__dict__.update(inspect=inspect,Any=object,Callable=__import__('typing').Callable)
        with patch.dict(sys.modules,{module.__name__:module}):
            exec(compile(tree,str(path),'exec'),vars(module))
            impl=lambda x:x+1
            fn=module.KernelOverride(lambda x:x,impl)
            self.assertIs(resolve(fn),impl)
            self.assertEqual(fn(6),7)
            fn.func=lambda x:x
            self.assertRaises(AssertionError,resolve,fn)
            self.assertRaises(AssertionError,resolve,object())
    def test_sampling_sources(self):
        for k,v in FILES.items():
            path=ROOT.parents[1]/'.codex-tmp/p3-static-src-20261210/qwen4'/k
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),v)
if __name__=='__main__':unittest.main()
