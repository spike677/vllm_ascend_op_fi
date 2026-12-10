import unittest,json,tempfile,types,sys
from pathlib import Path
from unittest.mock import patch
from p3_live_checks import compare_bindings,run,physical_recovery

class Checks(unittest.TestCase):
    def reference(self):
        return {'qwen38':{'rows':[{'rank':r,'public_name':'test','variants':[{'internal_name':'n','targets':['a'],'original_targets':['a']}]} for r in (0,1)]}}
    def observed(self):
        return {'n':{'results':[{'rank':r,'ok':True,'value':{'targets':[{'site':'a'}],'identity_sha256':str(r)}} for r in (0,1)]}}
    def test_exact_and_changed_target(self):
        v=self.observed();self.assertEqual(compare_bindings(self.reference(),v)['exact_target_rows'],2)
        v['n']['results'][1]['value']['targets'][0]['site']='b'
        self.assertEqual(len(compare_bindings(self.reference(),v)['differing_rows']),1)
    def test_missing_rank_refuses(self):
        v=self.observed();v['n']['results'].pop()
        with self.assertRaisesRegex(AssertionError,'RANK_MISSING'):compare_bindings(self.reference(),v)
    def test_refused_rpc_not_a_pass(self):
        v=self.observed();v['n']['results'][0]['ok']=False
        self.assertEqual(compare_bindings(self.reference(),v)['exact_target_rows'],1)
    def test_live_writer_creates_evidence_directories_before_rpc(self):
        recipes=types.ModuleType('fault_injection.b3.recipes');recipes.recipe=lambda n:({'scope':'role'},'sha')
        foundation=types.ModuleType('contract_foundation_window');foundation.zero=lambda rows:None
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,{'fault_injection.b3.recipes':recipes,'contract_foundation_window':foundation}):
            root=Path(d);reference=root/'reference.json';reference.write_text(json.dumps(self.reference()))
            def request(*args,**kw):
                self.assertTrue((root/'p3-bindings').is_dir());return self.observed()['n']
            def save(name,value):(root/name).write_text(json.dumps(value))
            w=types.SimpleNamespace(request=request,save=save)
            q=types.SimpleNamespace(generate=lambda *args:[])
            run(w,None,q,{'n':{'public_name':'test'}},[],{},lambda *a,**kw:None,root,reference)
            self.assertTrue((root/'p3-bindings/n.json').is_file())
            self.assertTrue((root/'p3-role-trials/summary.json').is_file())
    def test_physical_proof_required_after_weight_write(self):
        reply={'exit_code':0,'cleanup':{'ranks':[{'rank':r,'ok':True,'value':{'restored':True,'snapshots':[], 'final':{'targets':[{'applied':1}]}}} for r in (0,1)]}}
        with self.assertRaisesRegex(AssertionError,'PROOFS_MISSING'):physical_recovery(reply,'weight')
        for r in reply['cleanup']['ranks']:r['value']['snapshots']=[{'bytes':16,'before_sha256':'a'*64,'restored_sha256':'a'*64}]
        self.assertTrue(physical_recovery(reply,'weight')['checked'])
        reply['cleanup']['ranks'][1]['value']['snapshots'][0]['restored_sha256']='b'*64
        with self.assertRaisesRegex(AssertionError,'BYTES_DIFFER'):physical_recovery(reply,'weight')

if __name__=='__main__':unittest.main()
