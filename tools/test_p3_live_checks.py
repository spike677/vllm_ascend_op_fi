import unittest,json,tempfile,types,sys,io,urllib.error
from pathlib import Path
from unittest.mock import patch
from p3_live_checks import compare_bindings,run,physical_recovery,role_request,fixed_batch_warmup,actual_members,audit_members

class Checks(unittest.TestCase):
    def audit(self,members=(0,1)):
        return [dict(rank=r,ok=True,value=dict(owner=None,recovery_required=False,
            **{k:0 for k in ('active_hooks','kv_leases','method_pins','snapshots','native_regions','hccl_state','hccl_buffer_bytes','pending')})) for r in members]

    def test_audit_requires_every_noncontiguous_worker_and_zero_pending(self):
        members=(2,4,6,8);rows=self.audit(members)
        audit_members(rows,members)
        with self.assertRaisesRegex(AssertionError,'MEMBER_MISSING'):audit_members(rows[:-1],members)
        rows[-1]['value']['pending']=1
        with self.assertRaisesRegex(AssertionError,'PENDING'):audit_members(rows,members)
        rows=self.audit(members);rows[0]['ok']=False
        with self.assertRaisesRegex(AssertionError,'RPC'):audit_members(rows,members)

    def test_http_error_keeps_raw_body_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'p3-role-trials').mkdir();saved={};calls=[]
            error=urllib.error.HTTPError('http://localhost',400,'Bad Request',{},io.BytesIO(b'{"error":"original"}'))
            def request(*args,**kwargs):raise error
            w=types.SimpleNamespace(ROOT=root,request=request,save=lambda n,v:saved.__setitem__(n,v))
            m=types.SimpleNamespace(rpc=lambda action,payload:calls.append(action) or [])
            with self.assertRaises(urllib.error.HTTPError) as caught:role_request(w,m,'recipe','role','owner')
            self.assertIs(caught.exception,error)
            self.assertEqual((root/'p3-role-trials/recipe-http-error.bin').read_bytes(),b'{"error":"original"}')
            self.assertEqual(calls,['audit','status','evidence'])

    def test_new_image_has_exactly_one_predeclared_batch_warmup(self):
        foundation=types.ModuleType('contract_foundation_window');events=[]
        foundation.zero=lambda rows:events.append('zero')
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,{'contract_foundation_window':foundation}):
            root=Path(d);(root/'state.json').write_text(json.dumps(dict(profile='qwen4')))
            body=dict(prompt=['question']*8,max_tokens=4)
            (root/'validation.json').write_text(json.dumps(dict(profiles=dict(b8=dict(request=body)))))
            def save(n,v):events.append(('save',n,v))
            w=types.SimpleNamespace(save=save)
            m=types.SimpleNamespace(rpc=lambda action:events.append(action) or [])
            q=types.SimpleNamespace(generate=lambda *args:events.append(('generate',args[-1])))
            fixed_batch_warmup(w,m,q,root)
            self.assertEqual(sum(isinstance(e,tuple) and e[0]=='generate' for e in events),1)
            self.assertEqual(events[0][2]['warmup_runs'],1)
            self.assertFalse(events[0][2]['adaptive_retries'])
            self.assertEqual(events[-1],'zero')
            events.clear();(root/'state.json').write_text(json.dumps(dict(profile='026')))
            fixed_batch_warmup(w,m,q,root);self.assertEqual(events,[])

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
            (root/'validation.json').write_text(json.dumps(dict(profiles={'text':{'recovery_check':'engineering_observed_clean'}})))
            def request(*args,**kw):
                self.assertTrue((root/'p3-bindings').is_dir());return self.observed()['n']
            def save(name,value):(root/name).write_text(json.dumps(value))
            w=types.SimpleNamespace(request=request,save=save)
            q=types.SimpleNamespace(generate=lambda *args:[])
            m=types.SimpleNamespace(rpc=lambda *a:[{'rank':r,'ok':True,'value':{'members':[0,1]}} for r in (0,1)])
            run(w,m,q,{'n':{'public_name':'test'}},[],{},lambda *a,**kw:None,root,reference)
            self.assertTrue((root/'p3-bindings/n.json').is_file())
            self.assertTrue((root/'p3-role-trials/summary.json').is_file())
    def test_physical_proof_required_after_weight_write(self):
        reply={'exit_code':0,'cleanup':{'ranks':[{'rank':r,'ok':True,'value':{'restored':True,'snapshots':[], 'final':{'targets':[{'applied':1}]}}} for r in (0,1)]}}
        with self.assertRaisesRegex(AssertionError,'PROOFS_MISSING'):physical_recovery(reply,'weight')
        for r in reply['cleanup']['ranks']:r['value']['snapshots']=[{'bytes':16,'before_sha256':'a'*64,'restored_sha256':'a'*64}]
        self.assertTrue(physical_recovery(reply,'weight')['checked'])
        reply['cleanup']['ranks'][1]['value']['snapshots'][0]['restored_sha256']='b'*64
        with self.assertRaisesRegex(AssertionError,'BYTES_DIFFER'):physical_recovery(reply,'weight')

    def test_named_variants_do_not_collapse_to_one_role(self):
        recipes=types.ModuleType('fault_injection.b3.recipes');recipes.recipe=lambda n:({'scope':'same_role','kind':'activation'},'sha')
        foundation=types.ModuleType('contract_foundation_window');foundation.zero=lambda rows:None
        for per_variant,expected in ((False,1),(True,2)):
            with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,{'fault_injection.b3.recipes':recipes,'contract_foundation_window':foundation}):
                root=Path(d);reference=root/'reference.json';reference.write_text(json.dumps(self.reference()))
                (root/'validation.json').write_text(json.dumps(dict(profiles={'text':{'recovery_check':'engineering_observed_clean'}})))
                calls=[]
                def request(path,payload,**kwargs):
                    if path=='/collective_rpc':return self.observed()['n']
                    if payload['action']=='list':return dict(ranks=self.observed()['n']['results'])
                    calls.append(payload['payload']['name']);return dict(exit_code=4,code='REFUSED_BEFORE_ARM',recovery_required=False)
                def save(name,value):(root/name).write_text(json.dumps(value))
                w=types.SimpleNamespace(ROOT=root,request=request,save=save)
                m=types.SimpleNamespace(rpc=lambda *a:[{'rank':r,'ok':True,'value':{'members':[0,1]}} for r in (0,1)] if a[0]=='group' else self.observed()['n']['results'] if a[0]=='role_bindings' else self.audit())
                run(w,m,None,{'n':{'public_name':'first'},'second':{'public_name':'second'}},['first','second'],{},lambda *a,**kw:None,root,reference,per_variant=per_variant)
                self.assertEqual(len(calls),expected)
                summary=json.loads((root/'p3-role-trials/summary.json').read_text())
                self.assertEqual(len(summary['results']),expected)
                self.assertTrue(all(r['exit_code']==4 for r in summary['results']))

    def test_actual_noncontiguous_group_requires_every_member(self):
        rows=[{'rank':r,'ok':True,'value':{'members':[2,4,6,8]}} for r in (2,4,6,8)]
        self.assertEqual(actual_members(rows),(2,4,6,8))
        with self.assertRaisesRegex(AssertionError,'MEMBER_MISSING'):actual_members(rows[:-1])
        rows[-1]['value']['members']=[0,1]
        with self.assertRaisesRegex(AssertionError,'MEMBERS_DIVERGED'):actual_members(rows)

if __name__=='__main__':unittest.main()
