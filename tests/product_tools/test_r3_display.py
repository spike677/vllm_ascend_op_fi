import contextlib,io,json,tempfile,unittest,copy
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
from dcatpfi_tools.presentation import Presentation,summary,read_saved_output
from dcatpfi_tools.registry import query_all
from dcatpfi_tools.observations import Observations

class DisplayTests(unittest.TestCase):
 def test_raw_saved_once_and_preserved(self):
  value={'exit_code':4,'error':'OWNER_MISMATCH','ranks':[{'rank':0,'private':[1,2]}]};before=copy.deepcopy(value)
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()) as out:
   p=Presentation('enable',directory=d);p.emit(value)
   self.assertEqual(read_saved_output(out.getvalue()),value);self.assertEqual(value,before)
   with self.assertRaises(ValueError):p.emit(value)
 def test_enable_unknown_not_zero(self):
  text='\n'.join(summary('enable',{'result':{'enabled':True,'counts':{'complete':False}}}))
  self.assertIn('等待符合条件',text);self.assertNotIn('已施加=0',text)
 def test_clean_missing_rank_or_proof_never_success(self):
  proof={k:True for k in ('bytes_restored','restored','resources_zero','canary_exact')}
  value={'recovery':{'recovery':proof},'audit':{'ranks':[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)]}}
  self.assertIn('可以继续服务',summary('disable',value)[0])
  for key in proof:
   bad=copy.deepcopy(value);bad['recovery']['recovery'][key]=False
   self.assertIn('恢复未证实',summary('disable',bad)[0])
  value['audit']['ranks'].pop();self.assertIn('恢复未证实',summary('disable',value)[0])
 def test_show_current_record_only(self):
  s=summary('show',{'mechanism':'x','implementation_status':'PENDING_REVIEW','registration':{'implementation_status':'FORMAL_PASS'},'applicability':'AVAILABLE'})
  self.assertNotIn('PENDING_REVIEW',' '.join(s));self.assertIn('FORMAL_PASS',' '.join(s))
 def test_no_name_queries_all_not_first_and_missing_unknown(self):
  service={'service_id':'one','mechanisms':{'a':{},'b':{}}}
  replies=[{'exit_code':4,'error':'PRODUCT_SESSION_NOT_ACTIVE'},{'exit_code':0,'result':{'enabled':True,'owner':'b','counts':{'complete':True}},'presentation':{'generation':3}}]
  with patch('dcatpfi_tools.service_index.read',return_value=service),patch('dcatpfi_tools.service_index.resolve',side_effect=lambda n:dict(service=service,socket=n)),patch('dcatpfi_tools.product.invoke',side_effect=replies) as invoke:
   v=query_all();self.assertEqual(invoke.call_count,2);self.assertEqual(v['sessions'][1]['state'],'ACTIVE');self.assertEqual(v['sessions'][1]['generation'],3)
  with patch('dcatpfi_tools.service_index.read',return_value=service),patch('dcatpfi_tools.service_index.resolve',side_effect=lambda n:dict(service=service,socket=n)),patch('dcatpfi_tools.product.invoke',side_effect=[replies[0],OSError('rank missing')]):
   v=query_all();self.assertEqual(v['exit_code'],5);self.assertNotIn('无活动',' '.join(summary('status',v)))
 def test_request_origins_do_not_change_response(self):
  with tempfile.TemporaryDirectory() as d:
   o=Observations(d);o.reset('x');response={'choices':[{},{}]};old=copy.deepcopy(response)
   for kind in ('business','measurement','canary'):
    with o.scope(mechanism='x',origin=kind):o.completed(response)
   view=o.view('x',NS(identity=NS(owner='owner',generation=1)))
   self.assertEqual(view['request_counts'],dict(business=2,measurement=2,canary=2));self.assertEqual(response,old)
 def test_count_incomplete_is_unknown(self):
  v={'result':{'enabled':True,'counts':{'complete':False,'known_rank_total':{'applied':3}}}}
  self.assertIn('UNKNOWN',' '.join(summary('status',v)));self.assertIn('历史原件无来源字段',' '.join(summary('status',v)))
 def test_marker_missing_refused(self):
  with self.assertRaises(ValueError):read_saved_output('{"exit_code":0}')
 def test_list_uses_deployment_profile_not_named_candidate_profile(self):
  value={'session':{'candidates':[{'profile':'18.variance_under4'}]},'groups':{},'deployment_profile':'text_1024_tokens4'}
  self.assertIn('profile=text_1024_tokens4',summary('list',value)[0])
  del value['deployment_profile']
  self.assertIn('未知',summary('list',value)[0]);self.assertNotIn('18.variance_under4',summary('list',value)[0])

 def test_full_audit_is_on_disk_not_in_control_reply(self):
  import hashlib
  with tempfile.TemporaryDirectory() as d:
   o=Observations(d);value={'ranks':[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0,details='x'*300000) for r in (0,1)],'formal':[]}
   view=o.archive_audit(value);raw=Path(view['original']['path']).read_bytes()
   self.assertEqual(json.loads(raw),value);self.assertEqual(hashlib.sha256(raw).hexdigest(),view['original']['sha256']);self.assertLess(len(json.dumps(view)),2048)
