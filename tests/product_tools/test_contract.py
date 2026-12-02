import copy,json,tempfile,unittest
from pathlib import Path
from dcatpfi_tools.records import *
from dcatpfi_tools.dcat_compat import rewrite,map_exit,main as compat_main
from dcatpfi_tools import sessions
from unittest.mock import patch

META=[dict(mechanism='18.api_half',class_id='A.perturb',coverage=[dict(row=18,type='phenomenon')],aliases=['external.norm_half'],parameters={})]
class Names(unittest.TestCase):
 def test_vectors(self):
  cases=[('inject 18.api_half','inject m31382e6170695f68616c66'),('query 18.api_half where scale = 0.5','query m31382e6170695f68616c66 where scale = 0.5'),("inject 18.api_half (path) values ('a.b (x), =')","inject m31382e6170695f68616c66 (path) values ('a.b (x), =')"),("inject '18.api_half'","inject '18.api_half'"),('list fault (class) values (A.quant)','list fault (class) values (A.quant)'),('INJECT 18','INJECT m3138'),('list capabilities','list capabilities'),('query fault','query fault'),('show m31382e6170695f68616c66','show m31382e6170695f68616c66'),('  inject 18.api_half(x)','  inject m31382e6170695f68616c66(x)')]
  for a,b in cases:
   with self.subTest(a=a):self.assertEqual(rewrite(a),b)
 def test_resolve_alias_section_row(self):
  for name in ('18','18.api_half','external.norm_half',section('18.api_half')):self.assertEqual(resolve(name,META),META[0])
 def test_unknown_rejects(self):
  with self.assertRaises(Refusal):resolve('99',META)
 def test_row_ambiguity(self):
  extra=dict(META[0],mechanism='18.variance_under4',aliases=[])
  with self.assertRaises(Refusal) as cm:resolve('18',META+[extra])
  self.assertEqual(cm.exception.code,2)
  self.assertEqual(resolve('18',META+[extra],{'18.api_half'}),META[0])
 def test_class_and_alias_uniqueness(self):
  for second in (dict(META[0]),dict(META[0],mechanism='18.other'),dict(META[0],mechanism='18.other',aliases=['18.api_half'])):
   with self.assertRaises(Refusal):validate_metadata(META+[second])
 def test_exit_codes(self):
  self.assertEqual([map_exit(x) for x in (0,2,4,5,101,255,1)],[0,2,4,5,4,5,5])
 def test_installed_console_refusals_return_contract_codes(self):
  self.assertEqual(compat_main(['nonsense']),2)
  self.assertEqual(compat_main(['list fault (all) values (maybe)']),2)
  self.assertEqual(compat_main(['inject 18.api_half']),5)
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'cfe.cnf';path.write_text('')
   self.assertEqual(compat_main(['inject 18.api_half','--cfe',str(path)]),4)

class Registration(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.identity='a'*64;self.deploy='b'*64
  self.record=dict(mechanism='18.api_half',class_id='A.perturb',implementation_sha256=self.identity,deployment_id='a2-q38-tp2',deployment_identity='A2 Qwen TP2 0.26',deployment_sha256=self.deploy,mode='PRODUCT_REGISTERED',implementation_status='FORMAL_PASS',applicability='AVAILABLE',expected_ranks=[0,1])
  for key in ('result','effect','review'):
   p=self.root/(key+'.json');p.write_text(json.dumps({'status':'PASSED','mechanism':'18.api_half','implementation_sha256':self.identity,'deployment_sha256':self.deploy,'mode':'PRODUCT_REGISTERED'}));self.record[key]=dict(path=p.name,sha256=sha_file(p))
  scopes=[dict(owner=o,coverage=dict(observed=4,eligible=4,attempted=4,applied=4,changed=3,consumed=4,restored=4,failed=0),request_ids=['request-'+o],real_requests=True,real_consumer=True,region_bytes_restored=True,off_exact=True,health_exact=True,resources_zero=True,audit_zero=True,negative_controls=True) for o in ('a','b')]
  ad=dict(mode='PRODUCT_REGISTERED',mechanism='18.api_half',deployment_sha256=self.deploy,ranks=[dict(rank=r,implementation_sha256=self.identity,owners=['a','b'],scopes=scopes,real_requests=True,rank_counts=True,real_consumer=True,off_exact=True,health_exact=True,audit_zero=True,negative_controls=True) for r in (0,1)])
  p=self.root/'admission.json';p.write_text(json.dumps(ad));self.record['admission']=dict(path=p.name,sha256=sha_file(p))
  targets=['model.actual.norm']
  p=self.root/'census.json';p.write_text(json.dumps(dict(implementation_sha256=self.identity,deployment_sha256=self.deploy,mechanisms=[dict(mechanism='18.api_half',resolved_targets=targets,resolved_target_count=1)])))
  self.record.update(resolved_targets=targets,census=dict(path=p.name,sha256=sha_file(p)))
  from consistency_fixture import write
  write(self.root,self.record)
 def generated(self,record=None):
  record=record or self.record
  return generate(META,dict(implementation_sha256=self.identity,records=[record]),{'18.api_half':record['admission']},self.root)
 def test_deterministic_self_excluded_digest(self):
  first=self.generated();self.assertEqual(first,self.generated());verify_l3(first['records'])
  r=dict(first['records'][0]);h=r.pop('registration_sha256');self.assertEqual(h,digest(r))
 def test_each_evidence_missing_refuses(self):
  for key in ('result','effect','review','admission','census','consistency'):
   r=copy.deepcopy(self.record);r[key]={}
   with self.subTest(key=key),self.assertRaises(Refusal):self.generated(r)
 def test_consistency_must_be_recomputed_from_originals(self):
  p=self.root/'consistency-cycle2.json';data=load(p);data['owner']='changed-owner';p.write_text(json.dumps(data))
  bundle=self.root/'consistency-bundle.json';b=load(bundle);b['cycles'][2]['sha256']=sha_file(p);b['status']='PASSED'
  bundle.write_text(json.dumps(b));self.record['consistency']['sha256']=sha_file(bundle)
  with self.assertRaisesRegex(Refusal,'CONSISTENCY_NOT_PASSED'):self.generated()
 def test_cycle_two_cannot_be_reused_as_reopen_evidence(self):
  p=self.root/'consistency-bundle.json';b=load(p);b['cycles'][2]=b['cycles'][1]
  p.write_text(json.dumps(b));self.record['consistency']['sha256']=sha_file(p)
  with self.assertRaisesRegex(Refusal,'DISTINCT_CYCLE'):self.generated()
 def test_registration_rejects_missing_full_recovery_even_with_passing_canary(self):
  p=self.root/'consistency-cycle2.json';data=load(p)
  data['workers'][1]['phases']=[x for x in data['workers'][1]['phases'] if x['phase']!='health']
  p.write_text(json.dumps(data))
  bundle=self.root/'consistency-bundle.json';b=load(bundle);b['cycles'][2]['sha256']=sha_file(p)
  bundle.write_text(json.dumps(b));self.record['consistency']['sha256']=sha_file(bundle)
  with self.assertRaisesRegex(Refusal,'FULL_BASELINE_REPEAT_RECOVERY_PHASES_REQUIRED'):self.generated()
 def test_file_mutation_refuses(self):
  (self.root/'result.json').write_text('{}')
  with self.assertRaisesRegex(Refusal,'SHA_MISMATCH'):self.generated()
 def test_implementation_and_mode_refuse(self):
  for field,value in [('implementation_sha256','c'*64),('mode','PRODUCT_ACCEPTANCE_ONLY'),('class_id','O.perturb')]:
   with self.subTest(field=field),self.assertRaises(Refusal):self.generated(dict(self.record,**{field:value}))
 def test_rank_missing_and_wrong_identity(self):
  p=self.root/'admission.json';original=load(p)
  for ranks in (original['ranks'][:1],[dict(original['ranks'][0],implementation_sha256='c'*64),original['ranks'][1]]):
   p.write_text(json.dumps(dict(original,ranks=ranks)));self.record['admission']['sha256']=sha_file(p)
   with self.assertRaises(Refusal):self.generated()
 def test_no_same_owner_and_false_restoration(self):
  p=self.root/'admission.json';original=load(p)
  for change in ({'owners':['a','a']},{'off_exact':False},{'audit_zero':False}):
   p.write_text(json.dumps(dict(original,ranks=[dict(original['ranks'][0],**change),original['ranks'][1]])));self.record['admission']['sha256']=sha_file(p)
   with self.assertRaises(Refusal):self.generated()
 def test_product_cfe_excludes_acceptance(self):
  rows=self.generated()['records'];text,names=export_cfe(META,rows,'PRODUCT_REGISTERED');self.assertEqual(names,['18.api_half']);self.assertIn('acceptance_only = false',text)
  text,names=export_cfe(META,rows,'PRODUCT_ACCEPTANCE_ONLY');self.assertEqual(names,[])
 def test_scopes_counts_and_consumers_are_not_replaced_by_boolean_summary(self):
  p=self.root/'admission.json';original=load(p)
  for key,value in [('eligible',5),('failed',1),('consumed',3),('changed',5),('observed',True),('restored',0)]:
   modified=copy.deepcopy(original);modified['ranks'][0]['scopes'][0]['coverage'][key]=value
   p.write_text(json.dumps(modified));self.record['admission']['sha256']=sha_file(p)
   with self.subTest(key=key),self.assertRaises(Refusal):self.generated()
 def test_scope_recovery_and_request_ids_required(self):
  p=self.root/'admission.json';original=load(p)
  for change in ({'request_ids':[]},{'region_bytes_restored':False},{'real_consumer':False},{'resources_zero':False}):
   modified=copy.deepcopy(original);modified['ranks'][1]['scopes'][1].update(change)
   p.write_text(json.dumps(modified));self.record['admission']['sha256']=sha_file(p)
   with self.subTest(change=change),self.assertRaises(Refusal):self.generated()
 def test_cross_mechanism_admission_and_other_review_identity_rejected(self):
  for filename,field in [('admission','mechanism'),('review','implementation_sha256')]:
   p=self.root/(filename+'.json');original=load(p);modified=dict(original,**{field:'wrong'})
   p.write_text(json.dumps(modified));self.record[filename]['sha256']=sha_file(p)
   with self.assertRaises(Refusal):self.generated()
   p.write_text(json.dumps(original));self.record[filename]['sha256']=sha_file(p)
 def test_acceptance_cfe_excludes_pending(self):
  record=dict(self.record,implementation_status='CPU_PASSED',mode='PRODUCT_ACCEPTANCE_ONLY');r=self.generated(record)['records']
  text,names=export_cfe(META,r,'PRODUCT_ACCEPTANCE_ONLY');self.assertEqual(names,['18.api_half']);self.assertIn('NOT_ACCEPTED',text)
  text,names=export_cfe(META,r,'PRODUCT_REGISTERED');self.assertEqual(names,[])
 def test_damaged_record_refuses_export(self):
  r=self.generated()['records'];r[0]['mode']='PRODUCT_ACCEPTANCE_ONLY'
  with self.assertRaises(Refusal):export_cfe(META,r,'PRODUCT_ACCEPTANCE_ONLY')
 def test_duplicate_metadata_refuses(self):
  with self.assertRaises(Refusal):generate(META*2,dict(implementation_sha256=self.identity,records=[]),{},self.root)
 def test_e0_cannot_formal_register_or_export(self):
  with self.assertRaisesRegex(Refusal,'E0_CANNOT_REGISTER'):self.generated(dict(self.record,effect_status='E0'))
  rows=self.generated(dict(self.record,implementation_status='DEV_VERIFIED',mode='PRODUCT_ACCEPTANCE_ONLY',effect_status='E0'))['records']
  self.assertEqual(export_cfe(META,rows,'PRODUCT_ACCEPTANCE_ONLY')[1],[])
 def test_e0_in_effect_evidence_cannot_be_hidden_by_passed_review(self):
  p=self.root/'effect.json';p.write_text(json.dumps(dict(status='PASSED',effect_status='E0')));self.record['effect']['sha256']=sha_file(p)
  with self.assertRaisesRegex(Refusal,'E0_CANNOT_REGISTER'):self.generated()
 def test_census_identity_and_targets_and_digest(self):
  old=self.generated()['records'][0]['registration_sha256']
  p=self.root/'census.json';original=load(p)
  p.write_text(json.dumps(dict(original,annotation='added evidence')));self.record['census']['sha256']=sha_file(p)
  self.assertNotEqual(old,self.generated()['records'][0]['registration_sha256'])
  for change in ({'deployment_sha256':'c'*64},{'implementation_sha256':'c'*64},{'mechanisms':[]}):
   p.write_text(json.dumps(dict(original,**change)));self.record['census']['sha256']=sha_file(p)
   with self.subTest(change=change),self.assertRaises(Refusal):self.generated()
  p.write_text(json.dumps(original));self.record['census']['sha256']=sha_file(p)
  with self.assertRaisesRegex(Refusal,'TARGETS_UNPROVEN'):self.generated(dict(self.record,resolved_targets=['guessed.path']))

class DeploymentDisplay(unittest.TestCase):
 def test_current_l3_only_includes_e0_and_not_applicable(self):
  from dcatpfi_tools.registry import main
  import io,contextlib
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);meta=root/'meta.json';l3=root/'l3.json'
   other=dict(META[0],mechanism='18.other',aliases=[])
   meta.write_text(json.dumps(dict(mechanisms=META+[other])))
   record=dict(mechanism='18.api_half',mode='PRODUCT_ACCEPTANCE_ONLY',implementation_status='DEV_VERIFIED',applicability='AVAILABLE',effect_status='E0',resolved_targets=['actual.norm'])
   record['registration_sha256']=digest(record);l3.write_text(json.dumps(dict(records=[record])))
   for action in (['list'],['show','18.api_half']):
    out=io.StringIO()
    with patch.object(sessions,'select',return_value={'candidates':[]}),patch.object(sessions,'match_records',return_value=[record]),contextlib.redirect_stdout(out):
     self.assertEqual(main(['--metadata',str(meta),'--l3-registry',str(l3)]+action+['--json']),0)
    data=json.loads(out.getvalue());view=data['groups']['A.perturb'][0] if action[0]=='list' else data
    self.assertEqual(view['applicability_label'],'效果不成立');self.assertEqual(view['resolved_targets'],['actual.norm'])
    self.assertNotIn('18.other',out.getvalue())

class Session(unittest.TestCase):
 def test_socket_path_absolute(self):
  with self.assertRaises(Refusal):sessions.socket_stat('relative')
 def test_socket_regular_file_rejects(self):
  with tempfile.NamedTemporaryFile() as f:
   with self.assertRaises(Refusal):sessions.socket_stat(f.name)
 def test_explicit_before_env_and_sessions(self):
  with patch.dict('os.environ',{'DCAT_SOCKET':'/env'}),patch.object(sessions,'handshake',return_value=(None,dict(mode='PRODUCT_REGISTERED',deployment_sha256='a'*64,candidates=[]))) as h:
   sessions.select('/explicit','name');h.assert_called_once_with('dcatpfi-product','/explicit')
 def test_bad_session_name(self):
  with self.assertRaises(Refusal):sessions.select(name='../escape')
if __name__=='__main__':unittest.main()
