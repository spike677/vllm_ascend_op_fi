import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from dcatpfi_tools import sessions
from dcatpfi_tools.mechanism_identity import InstalledSources, verify_reuse
from demoncat.runtime.vllm_ascend.worker_extension import product_mechanism_identity as mi
from demoncat.runtime.vllm_ascend.worker_extension import product_registration as pr
from test_product_registration import identity


class ProductMechanismIdentity(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name);roots={}
        for i,prefix in enumerate(InstalledSources.PREFIXES):
            p=root/str(i);p.mkdir();roots[prefix]=p
        self.core=roots['src/demoncat/']/'core.py';self.core.write_bytes(b'value=1\n')
        self.sources=InstalledSources(roots,{})
        self.policy=dict(schema='dcat.closure.policy.v1',shared_files=['src/demoncat/core.py'],
            mechanisms={m:dict(private_files=[],catalogs=[]) for m in ('18.api_half','22.wrong_row')})
        self.authority=NS(authorize_operator=lambda principal,action:principal=='trusted')
        self.worker=NS(_demoncat_worker_fault_runtime=NS(_leases={},_tenants={}))
        self.auth=patch.object(mi,'authority_for',return_value=self.authority);self.auth.start();self.addCleanup(self.auth.stop)
        self.observed=patch.object(mi,'observe_identity',return_value=identity());self.observe=self.observed.start();self.addCleanup(self.observed.stop)
        self.range=identity()['request_range']

    def install(self,worker=None,release='1'*64):
        mi.install(worker or self.worker,authority=self.authority,operator='trusted',policy=self.policy,
            sources=self.sources,release_sha256=release)

    def binding(self,name='18.api_half',worker=None):
        return mi.capability_binding(worker or self.worker,name,request_range=self.range)

    def test_context_requires_trusted_bootstrap_before_attach_and_is_once(self):
        self.assertIsNone(self.binding())
        with self.assertRaises(PermissionError):
            mi.install(self.worker,authority=self.authority,operator='other',policy=self.policy,
                sources=self.sources,release_sha256='1'*64)
        self.worker._demoncat_worker_fault_runtime._tenants['a']=object()
        with self.assertRaisesRegex(ValueError,'BEFORE_ATTACH'):self.install()
        self.worker._demoncat_worker_fault_runtime._tenants.clear();self.install()
        with self.assertRaisesRegex(ValueError,'ALREADY_INSTALLED'):self.install()
        self.assertEqual(self.worker._demoncat_worker_fault_runtime._leases,{})

    def test_live_rank_neutral_identity_separates_release_and_checks_drift(self):
        self.install();first=self.binding()
        self.observe.return_value=identity(rank=1)
        self.assertEqual(first,self.binding())
        other=NS(_demoncat_worker_fault_runtime=NS(_leases={},_tenants={}))
        self.install(other,release='2'*64)
        self.assertTrue(verify_reuse(first,self.binding(worker=other)))
        self.core.write_bytes(b'value=2\n')
        with self.assertRaisesRegex(ValueError,'mechanism_closure'):
            verify_reuse(first,self.binding())
        self.observe.return_value['quant_model_description_sha256']=None
        with self.assertRaisesRegex(ValueError,'IDENTITY_MISSING'):self.binding()

    def test_policy_copy_and_unknown_mechanism_do_not_grant_identity(self):
        self.install();first=self.binding()
        self.policy['shared_files']=[]
        self.assertEqual(first,self.binding())
        with self.assertRaisesRegex(ValueError,'MECHANISM_UNKNOWN'):self.binding('unknown.variant')
        with patch.object(mi,'authority_for',return_value=object()):
            with self.assertRaisesRegex(ValueError,'AUTHORITY_CHANGED'):self.binding()

    def test_explicit_range_validation_keeps_old_default_strict(self):
        actual=identity();actual['request_range']['max_tokens']=16
        with self.assertRaisesRegex(ValueError,'request_range'):pr.validate_identity(actual)
        pr.validate_identity(actual,expected_request_range=actual['request_range'])
        with self.assertRaisesRegex(ValueError,'request_range'):
            pr.validate_identity(actual,expected_request_range=self.range)

    def candidates(self):
        self.install();rows=[]
        for name in ('18.api_half','22.wrong_row'):
            binding=self.binding(name)
            rows.append(dict(mechanism=name,mode='PRODUCT_ACCEPTANCE_ONLY',range=self.range,
                mechanism_identity=binding,registration_sha256=binding['registration_sha256'],
                deployment_sha256=binding['deployment_sha256'],session_sha256='f'*64))
        return rows

    def handshake(self,rows):
        with patch.object(sessions,'socket_stat',return_value=NS(st_ino=1,st_uid=1,st_gid=1)),patch.object(sessions,'invoke',return_value={'candidates':rows}):
            return sessions.handshake('fixture','/fixture.sock')[1]

    def test_handshake_accepts_distinct_mechanism_bindings_on_same_session(self):
        rows=self.candidates();self.assertNotEqual(rows[0]['registration_sha256'],rows[1]['registration_sha256'])
        info=self.handshake(rows);self.assertEqual(info['identity_protocol'],'mechanism_closure')
        record=dict(rows[0],implementation_status='DEV_VERIFIED')
        record['mechanism_identity']=dict(record['mechanism_identity'],release_sha256='2'*64)
        self.assertEqual(sessions.match_records([record],info),[record])
        bad=copy.deepcopy(record);bad['mechanism_identity']['mechanism_closure_sha256']='a'*64
        self.assertEqual(sessions.match_records([bad],info),[])
        self.assertEqual(sessions.match_records([dict(record,mechanism_identity=None)],info),[])

    def test_handshake_rejects_mixed_protocol_or_mismatched_range(self):
        rows=self.candidates();bad=copy.deepcopy(rows);bad[1]['mechanism_identity']=None
        with self.assertRaisesRegex(ValueError,'PROTOCOL_MIXED'):self.handshake(bad)
        bad=copy.deepcopy(rows);bad[0]['range']=dict(bad[0]['range'],max_tokens=16)
        with self.assertRaisesRegex(ValueError,'CLOSURE_MISMATCH'):self.handshake(bad)
        legacy=dict(mechanism='18.api_half',mode='PRODUCT_ACCEPTANCE_ONLY',registration_sha256='a'*64,
            mechanism_identity=None,session_sha256=None,deployment_sha256=None)
        self.assertEqual(self.handshake([legacy])['identity_protocol'],'legacy_session')
