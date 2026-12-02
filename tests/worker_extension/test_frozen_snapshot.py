import json,tempfile,unittest
from pathlib import Path
import test_frozen_identity as fixture
from dcatpfi_tools.frozen_identity import implementation_manifest,digest
from frozen_snapshot import build,verify_source,NATIVE_FILES


class Snapshot(unittest.TestCase):
    def test_tool_only_window_changes_preserve_frozen_product_and_runtime_bytes_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'repo';root.mkdir();native=fixture.FrozenIdentity().fixture(root)
            (root/'dcatpfi_tools/metadata.json').write_text('{}')
            for role,name in NATIVE_FILES.items():native[role].rename(root/name);native[role]=root/name
            manifest=implementation_manifest(root,native);record=root/'frozen.json'
            record.write_text(json.dumps(dict(implementation_sha256=digest(manifest),manifest=manifest)))
            a,identity=build(root,record,root)
            (root/'dcat-native-build.json').write_text('{"cann":"9.1.0"}')
            with self.assertRaisesRegex(ValueError,'SIDECAR_MISMATCH'):build(root,record,root)
            (root/'dcat-native-build.json').unlink()
            (root/'tests/test_gate.py').write_text('tool change')
            b,new=build(root,record,root)
            self.assertEqual(identity['implementation_sha256'],new['implementation_sha256'])
            self.assertNotEqual(identity['tool_manifest_sha256'],new['tool_manifest_sha256'])
            dest=Path(tmp)/'window'
            for name,raw in b.items():p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
            self.assertEqual(verify_source(dest),new)
            (dest/'native/libhccl_observe.so').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'NATIVE_BYTES'):verify_source(dest)
            (root/'dcatpfi_tools/effect_recovery.py').write_text('product change')
            changed, changed_identity=build(root,record,root)
            self.assertNotEqual(changed_identity['implementation_sha256'],new['implementation_sha256'])
            provenance=json.loads(changed['implementation_manifest.json'])
            self.assertEqual(provenance['release_implementation_sha256'],new['implementation_sha256'])
            self.assertTrue(provenance['evidence_reuse_requires_equivalence'])
            self.assertFalse(provenance['qualification_granted'])
