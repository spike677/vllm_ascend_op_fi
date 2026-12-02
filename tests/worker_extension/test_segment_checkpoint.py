import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import test_item_closing as fixtures
from tools.effect_service_session import ServiceCapture
from dcatpfi_tools.service_baseline import verify_checkpoint
from dcatpfi_tools.effect_consistency import review_files
from dcatpfi_tools.consistency_gate import verify as verify_gate
from dcatpfi_tools.records import Refusal
from tools.effect_service_session import original

class SegmentCheckpoint(unittest.TestCase):
 def test_l3_cannot_mix_old_closing_with_updated_raw(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);raw,cycles,*_=fixtures.ItemClosing().fixture(root)
   old=raw['service_closing']
   raw['service_closing']=original(root/'failed.json',dict(invalidated=True))
   identity={k:cycles[0].get(k) for k in ('mechanism','implementation_sha256','deployment_sha256')}
   identity['class_id']='fixture'
   bundle=dict(schema='dcat.tool_consistency.bundle.v1',**identity,
    cycles=[s['effect_raw'] for s in raw['scopes']+[raw['reopen_scope']]],
    service_closing=old,product_effect_raw=original(root/'raw.json',raw))
   record=dict(identity,consistency=original(root/'bundle.json',bundle))
   with self.assertRaisesRegex(Refusal,'CLOSING_REFERENCE_MISMATCH'):verify_gate(record,root)

 def test_failed_checkpoint_invalidates_segment_and_blocks_next_segment(self):
  with tempfile.TemporaryDirectory() as d,patch('tools.product_effect_probe.summarize',return_value={}),patch('tools.product_effect_probe.verify'):
   root=Path(d);cases,capture,rows=self.prepared(root)
   for i,item in enumerate(cases[:6]):
    raw=copy.deepcopy(item[0]);raw.pop('service_closing');capture.defer(raw,root/('item'+str(i)+'.json'))
   rows[1]['phases'][0]['logits'][0]['statistics']['fault_sha256']='f'*64
   with self.assertRaises(ValueError):
    capture.segment_checkpoint([dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)])
   self.assertEqual(capture.checkpoint_covered,0)
   self.assertTrue(capture.checkpoint_due())
   for i in range(6):
    raw=json.loads((root/('item'+str(i)+'.json')).read_bytes())
    self.assertEqual(review_files(raw)['status'],'NOT_PASSED')

 def prepared(self,root):
  cases=[fixtures.ItemClosing().fixture(root,mechanism='fixture.item'+str(i)) for i in range(7)]
  raw,cycles,baseline,end,*_=cases[0]
  rows=copy.deepcopy(end['cases']['standard']['workers'])
  def boot(action,**kwargs):return rows if action=='effect_raw_close' else []
  capture=ServiceCapture(boot,root=root,identities={},worker_identity=[],profile='unused')
  capture.record=baseline;capture.reference=cycles[0]['service_baseline']
  capture.plans={'standard':dict(sender=lambda *args:{},questions=dict(questions=[dict(prompt='x')]),sampling={})}
  return cases,capture,rows

 def test_last_passed_segment_survives_later_global_drift(self):
  with tempfile.TemporaryDirectory() as d,patch('tools.product_effect_probe.summarize',return_value={}),patch('tools.product_effect_probe.verify'):
   root=Path(d);cases,capture,rows=self.prepared(root)
   for i,item in enumerate(cases[:6]):
    raw=copy.deepcopy(item[0]);raw.pop('service_closing');capture.defer(raw,root/('item'+str(i)+'.json'))
    self.assertEqual(capture.checkpoint_due(),i==5)
   clean=[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)]
   ref=capture.segment_checkpoint(clean)
   checkpoint=json.loads(Path(ref['path']).read_bytes())
   self.assertEqual(checkpoint['completed_count'],6)
   before=(root/'item0.json').read_bytes()
   self.assertEqual(review_files(json.loads(before))['status'],'PASSED')
   last=copy.deepcopy(cases[6][0]);last.pop('service_closing');capture.defer(last,root/'item6.json')
   with self.assertRaisesRegex(ValueError,'AFTER_CHECKPOINT'):verify_checkpoint(cases[6][1][0],checkpoint)
   rows[0]['phases'][0]['logits'][0]['statistics']['fault_sha256']='f'*64
   with self.assertRaises(ValueError):capture.close()
   self.assertEqual((root/'item0.json').read_bytes(),before)
   self.assertEqual(review_files(json.loads(before))['status'],'PASSED')
   self.assertEqual(review_files(json.loads((root/'item6.json').read_bytes()))['status'],'NOT_PASSED')

 def test_checkpoint_requires_every_stimulus_zero_resources_and_six_unique_items(self):
  with tempfile.TemporaryDirectory() as d,patch('tools.product_effect_probe.summarize',return_value={}),patch('tools.product_effect_probe.verify'):
   root=Path(d);cases,capture,_=self.prepared(root)
   for i,item in enumerate(cases[:6]):
    raw=copy.deepcopy(item[0]);raw.pop('service_closing');capture.defer(raw,root/('item'+str(i)+'.json'))
   ref=capture.segment_checkpoint([dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)])
   checkpoint=json.loads(Path(ref['path']).read_bytes());record=cases[0][1][0]
   for kind in ('missing_case','dirty','rank','duplicate','count','drift'):
    bad=copy.deepcopy(checkpoint)
    if kind=='missing_case':bad['cases']={}
    elif kind=='dirty':bad['resource_audit'][0]['leases']=1
    elif kind=='rank':bad['resource_audit'].pop()
    elif kind=='duplicate':bad['completed_items'][-1]=bad['completed_items'][0]
    elif kind=='count':bad['completed_count']=12
    else:bad['cases']['standard']['workers'][1]['phases'][0]['logits'][0]['statistics']['fault_sha256']='f'*64
    with self.subTest(kind=kind),self.assertRaises(ValueError):verify_checkpoint(record,bad)

if __name__=='__main__':unittest.main()
