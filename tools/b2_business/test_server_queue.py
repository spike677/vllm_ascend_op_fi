import hashlib,json,tempfile,unittest
from pathlib import Path
from tools.b2_business.server_queue import trial_check,archive_window,audit
class QueueTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.item=dict(row=14,mechanism='external.row14_int8_token_post');self.case=self.root/'row-14-external_row14_int8_token_post';self.case.mkdir()
  self.rows=[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)]
  for name in ('negative','forced','cycle0','cycle1','cycle2','final'):self.write(name+'-audit',self.rows)
  self.write('direct-while-enabled',dict(active=True))
  self.write('run',dict(status='PASSED_AWAIT_REVIEW',active_at_end=False,mechanism=self.item['mechanism'],cycles=[dict(requests=n) for n in (31,1,1)],commands=[dict(returncode=4),dict(returncode=0)]));self.sums()
 def write(self,name,value):(self.case/(name+'.json')).write_text(json.dumps(value))
 def sums(self):self.write('SHA256',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.case.iterdir() if p.name!='SHA256.json'})
 def test_complete_evidence_not_qualification(self):self.assertFalse(trial_check(self.root,self.item)['qualification_granted'])
 def test_corruption_stops(self):
  self.write('forced-audit',[])
  with self.assertRaisesRegex(ValueError,'TRIAL_SHA'):trial_check(self.root,self.item)
 def test_nonzero_resources_stop(self):
  self.rows[1]['leases']=1;self.write('cycle2-audit',self.rows);self.sums()
  with self.assertRaisesRegex(ValueError,'AUDIT_NOT_ZERO'):trial_check(self.root,self.item)
 def test_missing_rank_stops(self):
  with self.assertRaisesRegex(ValueError,'EXACT_RANKS'):audit(self.rows[:1])
 def test_missing_original_stops(self):
  (self.case/'direct-while-enabled.json').unlink();self.sums()
  with self.assertRaisesRegex(ValueError,'TRIAL_REQUIRED'):trial_check(self.root,self.item)
 def test_archive_preserves_bytes_and_detects_change(self):
  (self.root/'summary.json').write_text('{"status":"PASSED_AWAIT_INDEPENDENT_REVIEW"}')
  first=archive_window(self.root);self.assertEqual(first,archive_window(self.root))
  self.write('run',{})
  with self.assertRaisesRegex(ValueError,'CLOSED_ORIGINAL_CHANGED'):archive_window(self.root)
if __name__=='__main__':unittest.main()
