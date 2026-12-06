import configparser
from pathlib import Path
import tempfile
import types
import unittest
import subprocess
import sys
from unittest.mock import patch
from dcatpfi_tools.b3_registry import cfe_text,main
from dcatpfi_tools.dcat_compat import _run
from dcatpfi_tools.records import unsection
from dcatpfi_tools.b3_registry import NAMES


class CFETests(unittest.TestCase):
    def test_host_frontend_does_not_import_device_stack(self):
        root=Path(__file__).resolve().parents[2]
        script='''import builtins,sys
sys.path[:0]=ROOTS
original=builtins.__import__
def guarded(name,*args,**kwargs):
    if name.split('.')[0] in ('torch','torch_npu','vllm','vllm_ascend'):
        raise AssertionError('host imported device stack: '+name)
    return original(name,*args,**kwargs)
builtins.__import__=guarded
from dcatpfi_tools.b3_registry import cfe_text,NAMES
from dcatpfi_tools.dcat_compat import rewrite
assert len(NAMES)==65 and cfe_text() and rewrite('show norm.output_gain')
'''.replace('ROOTS',repr([str(root),str(root/'src')]))
        result=subprocess.run([sys.executable,'-I','-c',script],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_all_65_names_roundtrip_existing_frontend_and_three_templates(self):
        cfg=configparser.ConfigParser(interpolation=None);cfg.read_string(cfe_text())
        self.assertEqual({unsection(n) for n in cfg.sections()},set(NAMES))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'cfe.cnf';path.write_text(cfe_text(),encoding='utf8')
            for name in NAMES:
                for verb,action in (('inject','enable'),('query','status'),('clean','disable')):
                    with patch('subprocess.run',return_value=types.SimpleNamespace(returncode=0)) as run:
                        self.assertEqual(_run([verb+' '+name,'--cfe',str(path),'--registry-cli','dcatpfi-b3-registry']),0)
                        self.assertEqual(run.call_args.args[0],['dcatpfi-b3-registry',action,name])

    def test_old_names_not_silently_aliased_and_fixed_recipe_has_no_parameters(self):
        with patch('dcatpfi_tools.b3_registry.cli_main') as call:
            self.assertEqual(main(['enable','18.api_half']),4);call.assert_not_called()
            with self.assertRaises(SystemExit):main(['enable','norm.output_gain','--param','factor=1'])
            call.assert_not_called()
            call.return_value=0
            self.assertEqual(main(['disable','norm.output_gain']),0)
            call.assert_called_once_with(['clean','norm.output_gain'])


if __name__=='__main__':unittest.main()
