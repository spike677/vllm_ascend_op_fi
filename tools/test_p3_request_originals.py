from pathlib import Path
import gzip,tempfile,unittest
from p3_request_originals import load

class PinnedOriginalsTests(unittest.TestCase):
    def test_identical_to_two_archived_windows(self):
        import json
        root=Path(__file__).resolve().parents[1]
        result=load(root/'tools')
        for name in ('w48','w49'):
            path=root/'.codex-tmp/p3-live-20261210'/name/'originals'/name/'c22-originals.json'
            self.assertEqual(result,json.loads(path.read_bytes()))
    def test_changed_request_or_missing_bundle_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):load(tmp)
            p=Path(tmp)/'p3-request-originals.json.gz'
            p.write_bytes(gzip.compress(b'{}'))
            with self.assertRaisesRegex(ValueError,'SHA_CHANGED'):load(tmp)

    def test_full_and_text_profile_bytes_equal_archived_windows(self):
        import json,sys,types
        root=Path(__file__).resolve().parents[1]
        sys.path.insert(0,str(root/'.codex-tmp/contracts-candidates/p3-core-qsa-reset-r1-20261211/source'))
        candidate=root/'.codex-tmp/contracts-candidates/p3-core-qsa-reset-r1-20261211/source'
        for name in ('dcatpfi_tools','fault_injection'):
            package=types.ModuleType(name);package.__path__=[str(candidate/name)]
            sys.modules[name]=package
        from p3_role_profiles import configure
        from fault_injection.b3.entry_contract_catalog import REGISTRY
        for window,names in [('w48',['quant.saturation']),('w49',None)]:
            with tempfile.TemporaryDirectory() as tmp:
                configure(tmp,load(root/'tools'),REGISTRY['recipes'],window_policy=True,selected_names=names)
                old=root/'.codex-tmp/p3-live-20261210'/window/'originals'/window/'validation.json'
                self.assertEqual((Path(tmp)/'validation.json').read_bytes(),old.read_bytes())

if __name__=='__main__':unittest.main()
