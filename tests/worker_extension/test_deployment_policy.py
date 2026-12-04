import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from demoncat.runtime.vllm_ascend.worker_extension import deployment_startup as startup


@unittest.skipUnless(os.name=='posix','Linux trusted policy permissions')
class Policy(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/'policy.json'
        self.policy=dict(schema='demoncat.deployment.policy.v1',source='BLUE_COMBINATION',
            operators={'p':['qwen38.bootstrap','install_formal_l3']},product_operator='p',persistent_operator='p',
            physical_cards=[2,5],registry=dict(path='/private/registry.json',expected_sha256='a'*64,native_paths={}))
    def write(self):
        raw=json.dumps(self.policy).encode();self.path.write_bytes(raw);self.path.chmod(0o600)
        return hashlib.sha256(raw).hexdigest()
    def test_no_rpc_fields_can_inject_code_or_replace_policy(self):
        sha=self.write();self.assertEqual(startup.read_policy(self.path,sha),self.policy)
        self.policy['module']='arbitrary';sha=self.write()
        with self.assertRaisesRegex(ValueError,'SCHEMA'):startup.read_policy(self.path,sha)
    def test_pin_and_private_permission(self):
        sha=self.write()
        with self.assertRaisesRegex(ValueError,'SHA_MISMATCH'):startup.read_policy(self.path,'0'*64)
        self.path.chmod(0o644)
        with self.assertRaisesRegex(ValueError,'PRIVATE_OWNER'):startup.read_policy(self.path,sha)
    def test_actions_are_explicit_not_wildcard(self):
        self.policy['operators']['p']=['*'];sha=self.write()
        with self.assertRaisesRegex(ValueError,'EXPLICIT_OPERATOR'):startup.read_policy(self.path,sha)
    def test_explicit_four_cards_is_inventory_not_tp_qualification(self):
        self.policy['physical_cards']=[0,1,2,3]
        self.assertEqual(startup.read_policy(self.path,self.write())['physical_cards'],[0,1,2,3])
        for bad in ([],[0,0],[True,1],[-1,0]):
            self.policy['physical_cards']=bad
            with self.assertRaisesRegex(ValueError,'DISTINCT_PHYSICAL'):startup.read_policy(self.path,self.write())
    def test_recheck_after_policy_drift_and_preserve_callback(self):
        callback=startup.policy_initializer(self.path,self.write())
        worker=object()
        with patch('demoncat.runtime.vllm_ascend.worker_extension.deployment_extension.initialize_deployment') as init:
            callback(worker)
            authorize=init.call_args.kwargs['authorize_operator']
            self.assertTrue(authorize('p','qwen38.bootstrap'))
            self.assertFalse(authorize('p','optional_effect_measurement'))
            self.assertFalse(authorize('other','qwen38.bootstrap'))
        self.policy['source']='YELLOW_DEDICATED_INSTANCE';self.write()
        with self.assertRaisesRegex(ValueError,'SHA_MISMATCH'):callback(worker)


class OptIn(unittest.TestCase):
    def test_no_environment_no_initializer_no_worker_import(self):
        with patch.object(startup,'_initializer',None),patch.dict(os.environ,{},clear=True),\
             patch.object(startup,'install_load_hook') as install:
            startup.register();install.assert_not_called()
