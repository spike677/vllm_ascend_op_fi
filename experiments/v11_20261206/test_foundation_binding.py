import concurrent.futures
import copy
import hashlib
import pathlib
import types
import unittest
from unittest.mock import patch

from fault_injection.b3.foundation_binding import current, finalize, mac, prepare
from fault_injection.b3.foundation_protocol import idle_clean
from test_foundation_protocol import make
from test_contract_runtime import Round


class BindingTests(unittest.TestCase):
    def setUp(self):
        p=patch.dict('os.environ',{'DCAT_V11_HOST_ATTESTATION_KEY':'e'*64});p.start();self.addCleanup(p.stop)

    def runtimes(self,n=2):
        exchange=Round(n)
        rs=[make(i,n,exchange.exchange) for i in range(n)]
        for r in rs:r.startup_identity_probe=dict(status='PASS',evidence={'CPU_simulation_only':True})
        def run(r):
            r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'one':4,'two':3}))
            r.runner.sample_tokens()
            idle_clean(r,{'round_id':'1'*32})
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as p:list(p.map(run,rs))
        return rs

    def envelope(self,rs):
        import dcatpfi_tools
        root=pathlib.Path(dcatpfi_tools.__path__[0])
        statement=dict(schema='dcat.foundation-host-check.v1',nonce='2'*32,members=list(rs[0].group.members),
            workers={str(r.rank):dict(boot_id=r.boot_id,report_sha256=r.foundation_protocol.report()['sha256']) for r in rs},
            host_source_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in (
                'b3_control.py','b3_verified_control.py','b3_contract_control.py','b3_serve.py')},
            ingress_drained=True,own_pause_resumed=True,mutation_recovery_tested=False)
        return dict(statement=statement,mac=mac(statement))

    def together(self,rs,payload):
        def run(r):
            try:return finalize(r,payload)
            except ValueError as e:return str(e)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(rs)) as p:return list(p.map(run,rs))

    def test_actual_cpu_frames_bind_only_foundation_for_n_rank_not_numerical_contracts(self):
        for n in (1,4,8):
            rs=self.runtimes(n);result=self.together(rs,self.envelope(rs))
            self.assertTrue(all(isinstance(v,dict) for v in result),result)
            for r in rs:
                self.assertEqual(r.contract_store.foundation()['status'],'PASS')
                self.assertEqual(sum(v['status']=='PASS' for v in r.contract_store.bindings.values()),4)
                self.assertEqual(r.contract_store.bindings['C20']['status'],'UNKNOWN')
                self.assertFalse(result[r.rank]['qualification_granted'])

    def test_untrusted_pass_wrong_key_and_changed_fact_refuse_every_rank(self):
        for alteration in ('PASS','wrong_key','resume'):
            rs=self.runtimes();e=self.envelope(rs)
            if alteration=='PASS':e={'PASS':True}
            elif alteration=='wrong_key':e['mac']='0'*64
            else:e['statement']['own_pause_resumed']=False
            out=self.together(rs,e)
            self.assertTrue(all(isinstance(v,str) and 'REFUSED' in v for v in out),out)
            self.assertTrue(all(r.contract_store.foundation()['status']=='UNKNOWN' for r in rs))

    def test_single_rank_stale_observation_refuses_all_before_commit(self):
        rs=self.runtimes();e=self.envelope(rs)
        rs[1].foundation_protocol.append('unreviewed_event')
        out=self.together(rs,e)
        self.assertTrue(all('OBSERVATION_CHANGED' in v for v in out),out)
        self.assertTrue(all(r.contract_store.foundation()['status']=='UNKNOWN' for r in rs))

    def test_missing_startup_identity_replay_and_foreign_binding_are_not_accepted(self):
        rs=self.runtimes();e=self.envelope(rs)
        rs[0].startup_identity_probe={'status':'UNKNOWN'}
        out=self.together(rs,e)
        self.assertTrue(all('STARTUP_IDENTITY_UNPROVEN' in v for v in out),out)
        rs=self.runtimes();e=self.envelope(rs)
        self.assertTrue(all(isinstance(v,dict) for v in self.together(rs,e)))
        self.assertTrue(all('REPLAY' in v for v in self.together(rs,e)))
        r=rs[0];r.runner.execute_model=lambda s:None
        with self.assertRaisesRegex(ValueError,'BINDING_CHANGED'):current(r)

    def test_missing_sampler_or_bad_request_join_cannot_be_replaced_with_signature(self):
        for alteration in ('sampler','row'):
            rs=self.runtimes()
            if alteration=='sampler':
                rs[0].foundation_protocol.events=[e for e in rs[0].foundation_protocol.events if e['kind']!='sample_end']
            else:
                next(e for e in rs[0].foundation_protocol.events if e['kind']=='logits_result')['request_row_join']=False
            out=self.together(rs,self.envelope(rs))
            self.assertTrue(all(isinstance(v,str) and 'REFUSED' in v for v in out),out)

    def test_changed_class_or_source_identity_invalidates_all_foundation_at_enable(self):
        from fault_injection.b3.contract_runtime import catalogue
        from test_foundation_protocol import BatchRunner
        rs=self.runtimes();self.together(rs,self.envelope(rs))
        with patch.object(BatchRunner,'sample_tokens',lambda self:None):
            catalogue(rs[0])
            self.assertEqual(rs[0].contract_store.foundation()['status'],'UNKNOWN')
        r=rs[1];one=next(iter(r.foundation_protocol.installed_sources))
        r.foundation_protocol.installed_sources[one]='0'*64
        catalogue(r)
        self.assertEqual(r.contract_store.foundation()['status'],'UNKNOWN')

    def test_live_unknown_groups_use_same_normalization_without_inventing_members(self):
        from fault_injection.b3.capability_inventory import normalized_topology,fact,build_inventory
        from test_shared_contracts import Model,groups
        raw=groups(size=4)
        raw['ep']=fact(None,['get_ep_group'],'AssertionError:EP is not initialized')
        raw['pcp']=fact(None,['get_pcp_group'],'AttributeError:no PCP API')
        inventory=build_inventory(Model(),topology=raw,environment={'CPU':True})
        self.assertNotEqual(raw,inventory['topology'])
        self.assertEqual(normalized_topology(raw),inventory['topology'])
        self.assertEqual(inventory['topology']['ep']['status'],'unknown')
        self.assertEqual(inventory['topology']['pcp']['status'],'unknown')
        changed=copy.deepcopy(raw);changed['tp']['value']['members']=[0,1,2,5]
        self.assertNotEqual(normalized_topology(changed),inventory['topology'])


if __name__=='__main__':unittest.main()
