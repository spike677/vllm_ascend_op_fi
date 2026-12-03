import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/overnight_20261203'))
from readonly_survey import native_probe,ReadonlySurveyExtension

class ReadonlySurveyTests(unittest.TestCase):
    def test_unknown_native_bytes_never_dlopen(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'lib.so';p.write_bytes(b'changed')
            with patch('readonly_survey.subprocess.run',side_effect=AssertionError('must not load unreviewed bytes')):
                self.assertEqual(native_probe(p,'0'*64,['symbol'])['status'],'NEEDS_ADAPTATION')
    def test_missing_symbol_is_not_applicable_and_never_invoked(self):
        with tempfile.TemporaryDirectory() as t:
            import hashlib
            p=Path(t)/'lib.so';p.write_bytes(b'reviewed')
            result=type('P',(),{'returncode':0,'stdout':b'loader output\nDCAT_NATIVE_SYMBOLS={"symbol": false}\nshutdown output','stderr':b''})()
            with patch('readonly_survey.subprocess.run',return_value=result) as command:
                r=native_probe(p,hashlib.sha256(p.read_bytes()).hexdigest(),['symbol'])
                self.assertEqual(r['status'],'NEEDS_ADAPTATION');self.assertFalse(r['calls_executed'])
                self.assertNotIn('getattr(lib',command.call_args.args[0][2])
    def test_readonly_rpc_has_no_arbitrary_path_or_authority_input(self):
        import inspect,os
        self.assertEqual(list(inspect.signature(ReadonlySurveyExtension.dcat_readonly_survey).parameters),['self'])
        obj=ReadonlySurveyExtension();obj.rank=0
        with patch.dict(os.environ,{'DCAT_NIGHT_READONLY':'0'}):
            self.assertEqual(obj.dcat_readonly_survey()['status'],'REFUSED')

if __name__=='__main__':unittest.main()
