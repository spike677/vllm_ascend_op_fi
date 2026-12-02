import copy,json,tempfile,unittest
from pathlib import Path
import test_effect_consistency as fixtures
from dcatpfi_tools.records import canonical,sha_file
from dcatpfi_tools.service_baseline import expand,verify_closing


class ServiceBaseline(unittest.TestCase):
    def test_bundle_same_container_path_resolves_distinct_unchanged_originals_by_sha(self):
        import hashlib
        from dcatpfi_tools.service_baseline import original
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);store=root/'originals';store.mkdir()
            refs=[]
            for value in (dict(window='R1'),dict(window='RF')):
                raw=canonical(value);sha=hashlib.sha256(raw).hexdigest()
                (store/sha).write_bytes(raw)
                refs.append(dict(path='/evidence/service-baseline.json',sha256=sha))
            self.assertEqual([original(r,root)['window'] for r in refs],['R1','RF'])
            (store/refs[0]['sha256']).write_bytes(canonical(dict(window='modified')))
            with self.assertRaisesRegex(ValueError,'SHA_MISMATCH'):original(refs[0],root)
            missing=dict(refs[0],sha256='f'*64)
            with self.assertRaisesRegex(ValueError,'SHA_MISMATCH'):original(missing,root)

    def fixture(self,root):
        record=fixtures.Consistency().record('owner')
        record.update(tool_manifest_sha256='1'*64,profile='text_1024_tokens4',
            cycle_index=1,
            questions=dict(sha256='2'*64,generation_tokens=4),
            sampling=dict(temperature=0,seed=42,max_tokens=4,logprobs=5))
        baseline=[];closing=[]
        for worker in record['workers']:
            worker['references']={'request':dict(token_ids=[1,2,3,4])}
            baseline.append(dict(rank=worker['rank'],references=copy.deepcopy(worker['references']),
                phases=copy.deepcopy([p for p in worker['phases'] if p['phase'] in ('baseline','repeat1')]),
                retained_tensor_bytes=0,full_logits_persisted=False,service_cache_bytes=32))
            health=copy.deepcopy(next(p for p in worker['phases'] if p['phase']=='health'));health['phase']='closing'
            closing.append(dict(rank=worker['rank'],phases=[health],retained_tensor_bytes=0,full_logits_persisted=False))
            worker['phases']=[p for p in worker['phases'] if p['phase'] not in ('baseline','repeat1')]
        identity={k:record[k] for k in ('implementation_sha256','tool_manifest_sha256','worker_identity','profile')}
        service=dict(schema='dcat.service.baseline.v1',**identity,cases={'standard':dict(
            questions_sha256='2'*64,generation_tokens=4,sampling=record['sampling'],batched=False,workers=baseline)})
        p=root/'baseline.json';p.write_bytes(canonical(service));ref=dict(path=str(p),sha256=sha_file(p),case_id='standard')
        record['service_baseline']=ref
        c=dict(schema='dcat.service.closing.v1',**identity,baseline_sha256=ref['sha256'],cases={'standard':dict(workers=closing)},
            cache_release=[dict(rank=r,service_cache_bytes=0,released_cpu_bytes=32) for r in (0,1)])
        path=root/'closing.json';path.write_bytes(canonical(c));cref=dict(path=str(path),sha256=sha_file(path))
        return record,service,c,cref

    def test_shared_original_expands_only_for_review_and_closing_is_bitwise(self):
        with tempfile.TemporaryDirectory() as d:
            r,b,c,ref=self.fixture(Path(d));before=canonical(r);expanded=expand(r)
            self.assertEqual(before,canonical(r));self.assertNotIn('service_baseline',expanded)
            self.assertEqual([p['phase'] for p in expanded['workers'][0]['phases']][:2],['baseline','repeat1'])
            self.assertTrue(verify_closing(r,ref))
            c['cases']['standard']['workers'][0]['phases'][0]['logits'][0]['statistics']['fault_sha256']='f'*64
            p=Path(ref['path']);p.write_bytes(canonical(c));ref['sha256']=sha_file(p)
            with self.assertRaisesRegex(ValueError,'NOT_BITWISE'):verify_closing(r,ref)

    def test_foreign_worker_profile_sampling_source_and_missing_closing_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            r,b,c,ref=self.fixture(Path(d))
            for field,value in [('profile','other'),('implementation_sha256','f'*64),
                                ('tool_manifest_sha256','f'*64),('worker_identity',[]),('sampling',{})]:
                bad=copy.deepcopy(r);bad[field]=value
                with self.subTest(field=field),self.assertRaises(ValueError):expand(bad)
            with self.assertRaisesRegex(ValueError,'HASHED_ORIGINAL'):verify_closing(r,None)
            c['cases']={};p=Path(ref['path']);p.write_bytes(canonical(c));ref['sha256']=sha_file(p)
            with self.assertRaisesRegex(ValueError,'ALL_CASES'):verify_closing(r,ref)

    def test_inline_record_keeps_old_behavior_and_sha_tampering_is_not_a_default(self):
        r=fixtures.Consistency().record('owner');self.assertIs(expand(r),r)
        with tempfile.TemporaryDirectory() as d:
            r,b,c,ref=self.fixture(Path(d));Path(r['service_baseline']['path']).write_text('{}')
            with self.assertRaisesRegex(ValueError,'SHA_MISMATCH'):expand(r)
