import contextlib,io,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from dcatpfi_tools.legacy_entry import main
from dcatpfi_tools.records import Refusal

class LegacyEntry(unittest.TestCase):
    def test_fixed_stdout_matches_yellow_and_uses_shared_parser(self):
        for code,original,wanted in [(4,'CFE_NAME_UNKNOWN: use list --all','dcat: command template mismatch'),(2,'PARAMETERS_NOT_SUPPORTED_V1','dcat: unsupported parameter')]:
            stdout=io.StringIO();stderr=io.StringIO()
            with contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr),patch('dcatpfi_tools.dcat_compat._run',side_effect=Refusal(original,code)) as call:
                self.assertEqual(main(['/approved/cfe.cnf','inject 99.unknown']),code)
            call.assert_called_once_with(['inject 99.unknown','--cfe','/approved/cfe.cnf'])
            self.assertIn(wanted,stdout.getvalue());self.assertEqual(stderr.getvalue(),'')
            from dcatpfi_tools.presentation import read_saved_output
            self.assertEqual(read_saved_output(stdout.getvalue())['error'],wanted)

    def test_registry_outputs_are_not_rewritten_or_prefixed(self):
        def run(*args):print('会话=无 部署=未连接 模式=STATIC');return 0
        stdout=io.StringIO()
        with contextlib.redirect_stdout(stdout),patch('dcatpfi_tools.dcat_compat._run',side_effect=run):
            self.assertEqual(main(['/approved/cfe.cnf','list fault']),0)
        self.assertEqual(stdout.getvalue(),'会话=无 部署=未连接 模式=STATIC\n')
