import copy,unittest
import test_effect_consistency as fixture
from dcatpfi_tools.measured_registration import verify
from dcatpfi_tools.records import Refusal
from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import MEASURED


class MeasuredRegistration(unittest.TestCase):
    def fixture(self):
        helper=fixture.Consistency()
        cycle=helper.with_recovery(helper.record('owner'))
        cycle.update(cycle_index=0,recovery_protocol=MEASURED)
        for worker in cycle['workers']:
            for phase in worker['phases']:
                for row in phase['logits']:row['request_id']=phase['phase']+'-'+str(row['logical_request'])
        record={k:cycle[k] for k in ('mechanism','implementation_sha256','deployment_sha256')}
        record['expected_ranks']=[0,1]
        scope=dict(owner=cycle['owner'],index=0,recovery_protocol=MEASURED)
        return record,cycle,scope

    def test_actual_full_recovery_replaces_only_automatic_canary(self):
        self.assertEqual(verify(*self.fixture())['status'],'PASSED')

    def test_sha_archived_compressed_baseline_and_tampering(self):
        import tempfile
        from pathlib import Path
        from dcatpfi_tools.records import canonical,sha_file
        record,cycle,scope=self.fixture()
        cycle.update(tool_manifest_sha256='1'*64,profile='text_1024_tokens4',cycle_index=1,
            questions=dict(sha256='2'*64,generation_tokens=4),sampling=dict(temperature=0,seed=42,max_tokens=4))
        scope['index']=1
        baseline=[]
        for worker in cycle['workers']:
            worker['references']={'request':dict(token_ids=[1,2,3,4])}
            baseline.append(dict(rank=worker['rank'],references=copy.deepcopy(worker['references']),
                phases=[p for p in worker['phases'] if p['phase'] in ('baseline','repeat1')],
                retained_tensor_bytes=0,full_logits_persisted=False,service_cache_bytes=32))
            worker['phases']=[p for p in worker['phases'] if p['phase'] in ('fault','off','health')]
        service=dict(schema='dcat.service.baseline.v1',**{k:cycle[k] for k in
            ('implementation_sha256','tool_manifest_sha256','worker_identity','profile')},
            cases={'standard':dict(questions_sha256='2'*64,generation_tokens=4,sampling=cycle['sampling'],batched=False,workers=baseline)})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);store=root/'originals';store.mkdir()
            p=root/'source.json';p.write_bytes(canonical(service));sha=sha_file(p)
            archive=store/sha;p.rename(archive)
            cycle['service_baseline']=dict(path='/absent/source.json',sha256=sha,case_id='standard')
            self.assertEqual(verify(record,cycle,scope,base=root)['status'],'PASSED')
            archive.write_bytes(b'{}')
            with self.assertRaisesRegex(Refusal,'SHA_MISMATCH'):verify(record,cycle,scope,base=root)

    def test_missing_rank_wrong_cycle_stale_request_and_hidden_drift_refuse(self):
        for kind in ('rank','cycle','request','hidden','protocol','no_measurement'):
            record,cycle,scope=self.fixture()
            if kind=='rank':cycle['workers'].pop()
            elif kind=='cycle':scope['index']=1
            elif kind=='protocol':cycle.pop('recovery_protocol')
            else:
                phase=next(p for p in cycle['workers'][0]['phases'] if p['phase']=='off')
                if kind=='request':
                    for r in phase['logits']:r['request_id']='fault-'+str(r['logical_request'])
                elif kind=='hidden':phase['hidden_calls'][0]['tensors'][0]['sha256']='f'*64
                else:phase['logits']=[]
            with self.subTest(kind=kind),self.assertRaises(Refusal):verify(record,cycle,scope)
