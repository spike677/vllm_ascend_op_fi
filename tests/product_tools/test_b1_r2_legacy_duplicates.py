import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from dcatpfi_tools.dcat_compat import main
from dcatpfi_tools.records import section

class LegacyDuplicates(unittest.TestCase):
    def execute(self, old, addition, command='inject 18.api_half'):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cfe.cnf';raw=(old+addition).encode();p.write_bytes(raw)
            stdout,stderr=io.StringIO(),io.StringIO()
            with patch.dict('os.environ',{'XDG_STATE_HOME':d}),contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr),patch('subprocess.run',return_value=SimpleNamespace(returncode=0)) as run:
                code=main([command,'--cfe',str(p)])
            self.assertEqual(p.read_bytes(),raw)
            return code,stdout.getvalue(),stderr.getvalue(),run.call_args_list

    def target(self):
        return '['+section('18.api_half')+']\nmechanism=18.api_half\n+ = dcatpfi-registry enable $mechanism$\n'

    def test_old_duplicates_warn_and_named_command_executes(self):
        old='[ai_model_inj]\npath=ai_model_inj.sh\n[ai_model_inj]\npath=ai_data_inj.sh\n'
        code,out,err,calls=self.execute(old,self.target())
        self.assertEqual(code,0);self.assertIn('CFE_LEGACY_DUPLICATE_SECTION_IGNORED',err)
        self.assertEqual(calls[0].args[0],['dcatpfi-registry','enable','18.api_half'])
        self.assertEqual(self.execute(old,self.target(),'list fault')[0],0)

    def test_target_duplicate_fields_and_names_still_refused(self):
        cases=[('',self.target()*2),('',self.target()+'mechanism=18.api_half\n'),
               ('[old]\nmechanism=18.api_half\n',self.target()),
               ('',self.target()+'+ = dcatpfi-registry enable 22.wrong_row\n')]
        for old,new in cases:
            with self.subTest(new=new):
                code,out,err,calls=self.execute(old,new)
                self.assertEqual(code,5);self.assertEqual(calls,[])

    def test_missing_and_extra_parameters_unchanged(self):
        self.assertEqual(self.execute('',self.target(),'inject unknown.name')[0],4)
        self.assertEqual(self.execute('',self.target(),'inject 18.api_half extra')[0],2)

if __name__=='__main__':unittest.main()
