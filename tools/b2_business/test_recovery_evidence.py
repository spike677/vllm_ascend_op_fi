import unittest
from types import SimpleNamespace as NS
from tools.effect_recovery_protocol import automatic_canary,protocol,AUTO,MEASURED


class RecoveryEvidenceTests(unittest.TestCase):
    def test_cycle_policy_is_read_after_enable_negotiates_it(self):
        from tests.worker_extension.test_product_effect_probe import Adapter,Session
        from tools.product_effect_probe import run
        class S(Session):
            def __init__(self,adapter,owner):
                super().__init__(adapter,owner);self.client=NS(recovery_protocol=AUTO)
            def enable(self):
                self.client.recovery_protocol=MEASURED
                return super().enable()
        class A(Adapter):
            def new_session(self):
                self.n+=1;return S(self,'owner-'+str(self.n))
        result=run(A(),['prompt'])
        self.assertTrue(all(s['recovery_protocol']==MEASURED for s in result['scopes']))

    def test_measured_persistent_traffic_uses_host_failure_boundary(self):
        from contextlib import contextmanager
        from tools.effect_persistent_adapter import PersistentAdapter
        events=[]
        @contextmanager
        def request(value):
            events.append(('before',value))
            try:yield
            finally:events.append(('after',value))
        gate=NS(snapshot=lambda:dict(accepting=True),request=lambda value:self.fail('raw gate bypasses host boundary'))
        client=NS(ingress=gate,recovery_protocol=MEASURED,request=request,canary_request={'tokens':4})
        adapter=object.__new__(PersistentAdapter);adapter.active_session=NS(client=client)
        adapter.sender=lambda p,s:events.append(('send',p)) or {'ok':True}
        self.assertEqual(adapter.infer(['real request'],{}),{'ok':True})
        self.assertEqual([e[0] for e in events],['before','send','after'])

    def test_measured_tool_reviewer_rechecks_actual_cycle_files(self):
        import copy,json,hashlib,tempfile
        from pathlib import Path
        from tests.worker_extension.test_effect_consistency import Consistency
        from tools.effect_consistency import review_files
        helper=Consistency()
        with tempfile.TemporaryDirectory() as temp:
            raw=dict(identity={'mechanism':'18.api_half'},implementation_sha256='a'*64,scopes=[])
            for index,owner in enumerate(('first','second','second')):
                cycle=helper.with_recovery(helper.record(owner))
                cycle.update(cycle_index=index,recovery_protocol=MEASURED)
                raw['identity']['mechanism']=cycle['mechanism'];raw['implementation_sha256']=cycle['implementation_sha256']
                for worker in cycle['workers']:
                    for phase in worker['phases']:
                        for row in phase['logits']:row['request_id']=phase['phase']+'-'+str(row['logical_request'])
                p=Path(temp)/f'{index}.json';p.write_text(json.dumps(cycle))
                ref=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                counts={key:1 for key in ('observed','eligible','attempted','applied','changed','consumed','restored')};counts['failed']=0
                scope=dict(index=index,owner=owner,recovery_protocol=MEASURED,worker_identity=cycle['worker_identity'],
                    effect_raw=ref,detached=True,evidence=dict(ranks=[dict(rank=rank,owner=owner,counts=counts,
                    consumer=True,bytes_restored=True,resources_zero=True,canary_exact=None) for rank in (0,1)]))
                if index==2:raw['reopen_scope']=scope
                else:raw['scopes'].append(scope)
            self.assertEqual(review_files(raw)['status'],'PASSED')
            bad=copy.deepcopy(raw);bad['scopes'][0]['evidence']['ranks'][0]['canary_exact']=True
            with self.assertRaisesRegex(ValueError,'MUST_NOT_CLAIM'):review_files(bad)
            p.write_text('{}')
            with self.assertRaisesRegex(ValueError,'SHA_MISMATCH'):review_files(raw)

    def test_old_auto_still_requires_original_canary_path(self):
        self.assertEqual(protocol(NS()),AUTO)
        self.assertIs(automatic_canary(NS(client=NS(recovery_protocol=AUTO)),{}),True)

    def test_measured_clean_never_claims_canary(self):
        session=NS(client=NS(recovery_protocol=MEASURED))
        proof=dict(bytes_restored=True,resources_zero=True,restored=True,canary_exact=None)
        self.assertIsNone(automatic_canary(session,dict(recovery=proof)))
        for key in ('bytes_restored','resources_zero','restored'):
            with self.assertRaisesRegex(ValueError,'CORE_RECOVERY'):
                automatic_canary(session,dict(recovery=dict(proof,**{key:False})))
        with self.assertRaisesRegex(ValueError,'MUST_NOT_CLAIM'):
            automatic_canary(session,dict(recovery=dict(proof,canary_exact=True)))

    def test_unknown_policy_refused(self):
        with self.assertRaisesRegex(ValueError,'PROTOCOL_UNKNOWN'):
            protocol(NS(client=NS(recovery_protocol='unknown')))


if __name__=='__main__':unittest.main()
