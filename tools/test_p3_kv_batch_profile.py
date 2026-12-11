import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from fault_injection.b3.entry_contract_catalog import REGISTRY
from p3_role_profiles import configure


class Tests(unittest.TestCase):
    def test_only_selected_key_quant_uses_original_b8(self):
        selected=['kv.key_quant.int4.head_post','kv.key_quant.int4.token_post']
        registry=REGISTRY['recipes']
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            digest=configure(root,{},registry,window_policy=True,selected_names=selected,kv_batch=True)
            raw=(root/'validation.json').read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),digest)
            data=json.loads(raw);self.assertEqual(len(data['profiles']['b8']['request']['prompt']),8)
            for name,entry in registry.items():
                if entry['public_name'] in selected:self.assertEqual(data['recipes'][name],'b8')
                elif entry['public_name'].startswith('kv.'):self.assertEqual(data['recipes'][name],'text')
            self.assertTrue(all(p['recovery_check']=='engineering_observed_clean' for p in data['profiles'].values()))

    def test_no_implicit_misdirect_or_pre_rope_extension(self):
        for selected in (None,['kv.misdirect.in_block'],['kv.key_quant.int4.head_pre']):
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(AssertionError,'EXPLICIT_SCOPE'):
                    configure(Path(directory),{},REGISTRY['recipes'],window_policy=True,selected_names=selected,kv_batch=True)


if __name__=='__main__':unittest.main()
