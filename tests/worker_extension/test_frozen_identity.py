import tempfile,unittest
from pathlib import Path
from dcatpfi_tools.frozen_identity import implementation_manifest,tool_manifest,digest,verify_manifest,METADATA


class FrozenIdentity(unittest.TestCase):
    def fixture(self,root):
        for name in (*METADATA,'src/model.py','fault_injection/site.py','fault39/src/native.py',
                     'dcatpfi_tools/effect_recovery.py','native_execution_strategy/data.json',
                     'engineering_closure/runtime.py','experiments/suite/probe.py','tests/test_gate.py','tools/review.py'):
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('original')
        result={}
        for role in ('postwrite','hccl_quant','hccl_observe'):
            p=root/(role+'.so');p.write_bytes(b'\x7fELFfixture'+role.encode());result[role]=p
        return result

    def test_tool_change_does_not_change_implementation_but_product_binary_and_metadata_do(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);native=self.fixture(root);a=implementation_manifest(root,native);t=tool_manifest(root)
            for name in ('experiments/suite/probe.py','tests/test_gate.py','tools/review.py'):
                (root/name).write_text('tool changed')
            self.assertEqual(a,implementation_manifest(root,native));self.assertNotEqual(digest(t),digest(tool_manifest(root)))
            for name in ('src/model.py','dcatpfi_tools/effect_recovery.py','pyproject.toml','native_execution_strategy/data.json'):
                p=root/name;old=p.read_bytes();p.write_text('product changed')
                with self.subTest(name=name):self.assertNotEqual(digest(a),digest(implementation_manifest(root,native)))
                p.write_bytes(old)
            native['postwrite'].write_bytes(b'\x7fELFchanged')
            self.assertNotEqual(digest(a),digest(implementation_manifest(root,native)))

    def test_install_coverage_missing_binaries_and_tampering_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);native=self.fixture(root)
            a=implementation_manifest(root,native,installed_sources=['src/model.py'])
            self.assertTrue(verify_manifest(a,digest(a),schema='dcat.frozen.implementation.v1'))
            with self.assertRaisesRegex(ValueError,'OUTSIDE_IMPLEMENTATION'):implementation_manifest(root,native,installed_sources=['tools/review.py'])
            with self.assertRaisesRegex(ValueError,'ALL_THREE'):implementation_manifest(root,{})
            with self.assertRaisesRegex(ValueError,'MISMATCH'):verify_manifest(a,'f'*64,schema='dcat.frozen.implementation.v1')
            a['native'].pop('postwrite')
            with self.assertRaisesRegex(ValueError,'INCOMPLETE'):verify_manifest(a,digest(a),schema='dcat.frozen.implementation.v1')
