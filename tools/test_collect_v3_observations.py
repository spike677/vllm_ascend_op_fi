import unittest
from collect_v3_observations import outcome
class Tests(unittest.TestCase):
    def test_proven_pass_and_prearm_refusal_are_distinct(self):
        self.assertEqual(outcome(dict(status='PASSED')),'PASSED')
        self.assertEqual(outcome(dict(status='REFUSED',unchanged_before_arm=True)),'REFUSED_BEFORE_ARM')
    def test_missing_proof_is_unresolved_not_a_negative_agreement(self):
        self.assertEqual(outcome(dict(status='REFUSED')),'UNRESOLVED')
        self.assertEqual(outcome(dict(status='INTERRUPTED')),'UNRESOLVED')
    def test_failed_injection_and_rebuild_are_failures_even_when_service_recovers(self):
        self.assertEqual(outcome(dict(status='REFUSED',recovery_independently_proven=True)),'FAILED')
        self.assertEqual(outcome(dict(status='IN_PROCESS_RECOVERY_FAILED_SERVICE_REBUILT')),'FAILED')
    def test_collection_checks_frozen_identity_original_hashes_and_all_rank_audit(self):
        import tempfile,json,hashlib
        from pathlib import Path
        from collect_v3_observations import collect,sha
        for failure in (None,'prediction','receipt','rank','unfinished'):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as tmp:
                base=Path(tmp);root=base/'window';root.mkdir();folder=root/'p3-role-trials';folder.mkdir()
                def save(path,value):path.write_text(json.dumps(value),encoding='utf-8')
                prediction=base/'prediction.json';save(prediction,dict(status='FROZEN_PROSPECTIVE_V3',model='glm',image='026',identity={'model_config_sha256':'config'},rows=[{'internal_name':'row'}]))
                save(root/'state.json',dict(window_closed=True,isolation_removed=True,source_manifest_sha256='source',model='glm',profile='026',started_at='2026-12-12T04:00:00+08:00'))
                save(root/'launch.json',['docker','run','sha256:'+'a'*64])
                save(root/'model-selection.json',dict(model='glm',config_sha256='config',prediction_sha256_by_image={'026':sha(prediction)},frozen_prediction_commit='frozen'))
                members=(2,4,6,8)
                save(root/'actual-workers.json',[dict(rank=r,ok=True,value={'members':members}) for r in members])
                audit=[dict(rank=r,ok=True,value=dict(owner=None,recovery_required=False,**{k:0 for k in ('active_hooks','kv_leases','method_pins','snapshots','native_regions','hccl_state','hccl_buffer_bytes','pending')})) for r in members]
                if failure=='rank':audit.pop()
                save(folder/'row-audit.json',audit);save(folder/'row.json',{'sample':'original'})
                review=base/'review.json';save(review,dict(window='test',source_manifest_sha256='source',roles={'results':[dict(internal_name='row',status='PASSED',receipt_sha256=sha(folder/'row.json'))]}))
                if failure=='unfinished':
                    save(folder/'row.json',dict(exit_code=5,code='ENGINE_STOPPED',recovery_required=True))
                    save(review,dict(window='test',source_manifest_sha256='source',roles={'results':[]},not_passed=[dict(internal_name='row',status='NOT_PASSED',exit_code=5,code='ENGINE_STOPPED',receipt_sha256=sha(folder/'row.json'))]))
                save(root/'SHA256SUMS.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*.json')})
                if failure=='prediction':save(prediction,{'changed':True})
                if failure=='receipt':save(folder/'row.json',{'tampered':True})
                if failure=='unfinished':
                    rows=collect(root,review,prediction);self.assertEqual(rows[0]['status'],'UNRESOLVED');self.assertFalse(rows[0]['all_workers_proven']);self.assertFalse(rows[0]['recovery_proven'])
                elif failure:
                    with self.assertRaises((AssertionError,KeyError)):collect(root,review,prediction)
                else:
                    rows=collect(root,review,prediction);self.assertEqual(len(rows),1);self.assertEqual(rows[0]['status'],'PASSED');self.assertTrue(rows[0]['all_workers_proven'])

if __name__=='__main__':unittest.main()
