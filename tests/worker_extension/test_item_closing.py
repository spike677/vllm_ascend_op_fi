import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import test_service_baseline as service_fixture
from dcatpfi_tools.records import canonical,sha_file
from dcatpfi_tools.service_baseline import verify_closing
from dcatpfi_tools.effect_consistency import review_three,review_files
from tools.effect_service_session import ServiceCapture,original


class ItemClosing(unittest.TestCase):
    def fixture(self,root,mechanism='18.api_half'):
        record,baseline,global_end,global_ref=service_fixture.ServiceBaseline().fixture(root)
        record['mechanism']=mechanism
        refs={'prompt'+str(i):dict(token_ids=[1,2,3,4]) for i in range(8)}
        for w in record['workers']:w['references']=copy.deepcopy(refs)
        for w in baseline['cases']['standard']['workers']:w['references']=copy.deepcopy(refs)
        bp=Path(record['service_baseline']['path']);bp.write_bytes(canonical(baseline))
        record['service_baseline']['sha256']=sha_file(bp)
        global_end['baseline_sha256']=sha_file(bp)
        gp=Path(global_ref['path']);gp.write_bytes(canonical(global_end));global_ref['sha256']=sha_file(gp)
        cycles=[];scopes=[]
        for i,owner in enumerate(('a','b','b')):
            c=copy.deepcopy(record);c.update(owner=owner,cycle_index=i)
            if i==0:
                for w in c['workers']:
                    tf=copy.deepcopy(next(p for p in w['phases'] if p['phase']=='fault'))
                    tf.update(phase='fault_tf',teacher_forcing=True)
                    for row in tf['logits']:row['statistics']['same_prefix']=True
                    w['phases'].append(tf)
            path=root/(mechanism+'-cycle'+str(i)+'.json');ref=original(path,c);cycles.append(c)
            scopes.append(dict(index=i,owner=owner,worker_identity=c['worker_identity'],effect_raw=ref,
                detached=dict(status='PRODUCT_DETACHED'),evidence=dict(ranks=[dict(rank=r,owner=owner,
                    consumer=True,bytes_restored=True,resources_zero=True,canary_exact=True) for r in (0,1)])))
        raw=dict(identity=dict(mechanism=mechanism),scopes=scopes[:2],reopen_scope=scopes[2])
        cp=root/(mechanism+'-completed.json');cref=original(cp,raw)
        cert=dict(schema='dcat.item.closing.v1',mechanism=mechanism,completed_result=cref,
            baseline_sha256=record['service_baseline']['sha256'],
            **{k:record[k] for k in ('implementation_sha256','tool_manifest_sha256','worker_identity','profile')})
        ip=root/(mechanism+'-item.json');iref=original(ip,cert)
        raw['service_closing']=iref
        return raw,cycles,baseline,global_end,global_ref,cert

    def refresh(self,root,raw,cycles,cert):
        for scope,cycle in zip(raw['scopes']+[raw['reopen_scope']],cycles):
            p=Path(scope['effect_raw']['path']);p.write_bytes(canonical(cycle));scope['effect_raw']['sha256']=sha_file(p)
        p=Path(cert['completed_result']['path']);saved=copy.deepcopy(raw);saved.pop('service_closing',None)
        p.write_bytes(canonical(saved));cert['completed_result']['sha256']=sha_file(p)
        p=Path(raw['service_closing']['path']);p.write_bytes(canonical(cert));raw['service_closing']['sha256']=sha_file(p)

    def test_completed_item_survives_engine_exit_in_following_partial_item(self):
        with tempfile.TemporaryDirectory() as d:
            raw,cycles,*_=self.fixture(Path(d))
            self.assertEqual(review_files(raw)['status'],'PASSED')
            self.assertEqual(review_three(cycles,service_closing=raw['service_closing'])['completion_basis'],'dcat.item.closing.v1')
            partial=copy.deepcopy(cycles[:2])
            self.assertEqual(review_three(partial)['status'],'NOT_PASSED')
            self.assertEqual(review_files(raw)['status'],'PASSED')

    def test_last_health_and_off_must_match_original_service_baseline(self):
        for phase in ('off','health'):
            with self.subTest(phase=phase),tempfile.TemporaryDirectory() as d:
                root=Path(d);raw,cycles,_,_,_,cert=self.fixture(root)
                p=next(p for p in cycles[-1]['workers'][1]['phases'] if p['phase']==phase)
                p['logits'][0]['statistics']['fault_sha256']='f'*64
                self.refresh(root,raw,cycles,cert)
                with self.assertRaisesRegex(ValueError,'ITEM_CLOSING_NOT_BITWISE'):
                    verify_closing(cycles[0],raw['service_closing'])

    def test_missing_rank_dirty_resources_and_bad_canary_reject_item_seal(self):
        for kind in ('rank','resources_zero','canary_exact','bytes_restored','detach'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as d:
                root=Path(d);raw,cycles,_,_,_,cert=self.fixture(root);last=raw['reopen_scope']
                if kind=='rank':last['evidence']['ranks'].pop()
                elif kind=='detach':last['detached']=None
                else:last['evidence']['ranks'][1][kind]=False
                self.refresh(root,raw,cycles,cert)
                with self.assertRaises(ValueError):verify_closing(cycles[0],raw['service_closing'])

    def test_normal_end_drift_overrides_successful_item_proof(self):
        with tempfile.TemporaryDirectory() as d:
            raw,cycles,_,end,ref,_=self.fixture(Path(d))
            self.assertEqual(review_files(raw)['status'],'PASSED')
            end['cases']['standard']['workers'][1]['phases'][0]['logits'][0]['statistics']['fault_sha256']='f'*64
            p=Path(ref['path']);p.write_bytes(canonical(end));ref['sha256']=sha_file(p)
            raw['service_closing']=ref
            self.assertEqual(review_files(raw)['status'],'NOT_PASSED')

    def test_tool_seals_before_next_item_and_publishes_drift_for_all_pending(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw,cycles,baseline,end,_,_=self.fixture(root)
            # The fixture's normal closing was not produced by this capture.
            (root/'closing.json').unlink()
            dirty=copy.deepcopy(end['cases']['standard']['workers'])
            dirty[0]['phases'][0]['logits'][0]['statistics']['fault_sha256']='f'*64
            def boot(action,**kwargs):return dirty if action=='effect_raw_close' else []
            capture=ServiceCapture(boot,root=root,identities={},worker_identity=[],profile='unused')
            capture.record=baseline;capture.reference=cycles[0]['service_baseline'];capture.failure_containment=False
            capture.plans={'standard':dict(sender=lambda *a:{},questions=dict(questions=[dict(prompt='x')]),sampling={})}
            target=root/'published.json';raw.pop('service_closing')
            with patch('tools.product_effect_probe.summarize',return_value={}),patch('tools.product_effect_probe.verify'):
                self.assertEqual(capture.defer(raw,target)['status'],'ITEM_CLOSED')
                other=copy.deepcopy(raw);other.pop('service_closing')
                self.assertEqual(capture.defer(other,root/'second.json')['status'],'ITEM_CLOSED')
            self.assertEqual(review_files(json.loads(target.read_bytes()))['status'],'PASSED')
            with self.assertRaises(ValueError):capture.close()
            self.assertEqual(review_files(json.loads(target.read_bytes()))['status'],'NOT_PASSED')
            self.assertEqual(json.loads(target.with_name('published_page.json').read_bytes())['reason'],'SERVICE_CLOSING_DRIFT')
            self.assertEqual(review_files(json.loads((root/'second.json').read_bytes()))['status'],'NOT_PASSED')



    def test_unrelated_cycle_cannot_reuse_completed_proof(self):
        with tempfile.TemporaryDirectory() as d:
            raw,cycles,*_=self.fixture(Path(d))
            changed=copy.deepcopy(cycles[0]);changed['owner']='other-owner'
            with self.assertRaisesRegex(ValueError,'RECORD_NOT_IN_COMPLETED'):
                verify_closing(changed,raw['service_closing'])

    def test_interrupted_service_closing_preserves_sealed_item_only(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw,cycles,baseline,*_=self.fixture(root)
            def boot(*args,**kwargs):raise RuntimeError('ENGINE_EXITED_IN_NEXT_ITEM')
            capture=ServiceCapture(boot,root=root,identities={},worker_identity=[],profile='unused')
            capture.record=baseline;capture.reference=cycles[0]['service_baseline']
            capture.plans={'standard':dict(sender=lambda *a:{},questions=dict(questions=[dict(prompt='x')]),sampling={})}
            target=root/'published.json';raw.pop('service_closing')
            with patch('tools.product_effect_probe.summarize',return_value={}),patch('tools.product_effect_probe.verify'):
                capture.defer(raw,target)
            before=target.read_bytes()
            with self.assertRaisesRegex(RuntimeError,'ENGINE_EXITED'):capture.close()
            self.assertEqual(target.read_bytes(),before)
            self.assertEqual(review_files(json.loads(before))['status'],'PASSED')
            self.assertTrue((root/'service-closing-incomplete.json').is_file())
            self.assertFalse((root/'service-closing.json').exists())

if __name__=='__main__':unittest.main()
