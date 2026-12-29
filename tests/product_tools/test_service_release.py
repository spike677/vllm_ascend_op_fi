"""Negative controls for the internal service package. No device or network access."""
import ast
import io
import unittest
from zipfile import ZipFile

from tools.service_release.gate import ALIASES, COMMANDS, DYNAMIC, WORKER, closure, verify, references
from tools.service_release.inventory import inventory, sha, source_path


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.files={'x.dist-info/entry_points.txt':'[console_scripts]\n'+''.join(
            f'{k} = {v}\n' for k,v in COMMANDS.items()),
            'fault_injection/b3/projection_targets.json':'{}'}
        for ref in (*COMMANDS.values(),*DYNAMIC):
            key,symbol=ref.split(':')
            path=key.replace('.','/')+'.py'
            if key==WORKER:
                self.entry=key.replace('.','/')+'/__init__.py'
                self.files[self.entry]='class '+symbol+':\n'
                continue
            if ref in ALIASES:
                module, name=ALIASES[ref]
                source=f'from {module} import {name} as {symbol}\n'
            else:
                source='def '+symbol+'(): pass\n'
            self.files[path]=self.files.get(path,'')+source
        for method in ('dcat_effect','dcat_service','dcat_visual_step','dcat_reload_evidence','dcat_resident_readback'):
            backend='effect_worker' if method=='dcat_effect' else 'service_dedicated_worker'
            self.files['dcatpfi_tools/'+backend+'.py']+=f'def {method}(): pass\n'
            self.files[self.entry]+=f'    def {method}(self):\n        from dcatpfi_tools.{backend} import {method}\n'
        self.path='dcatpfi_tools/service_entry.py'

    def collect(self,**extra):
        raw=io.BytesIO()
        with ZipFile(raw,'w') as wheel:
            for name,text in self.files.items():
                wheel.writestr(name,text)
        sources={source_path(name):sha(text.encode()) for name,text in self.files.items()}
        sources.update(extra)
        with ZipFile(raw) as wheel:
            return verify(wheel,sources,{})

    def test_import_paths(self):
        self.files[self.path]+='from . import service_pivot\n'
        self.files['dcatpfi_tools/service_pivot.py']='from importlib import import_module as link\n'
        self.files['dcatpfi_tools/service_pivot.py']+='def lazy(): return link("dcatpfi_tools.service_socket")\n'
        _,proof=self.collect()
        self.assertIn('dcatpfi_tools.service_socket',proof['reachable'][COMMANDS['dcat']])
        self.files['dcatpfi_tools/service_pivot.py']+='def bad(): return link("to"+"ols.builder")\n'
        with self.assertRaisesRegex(ValueError,'DEV_IMPORT'):
            self.collect()

    def test_incomplete_dynamic_dispatch(self):
        for code,reason in [
            ('import importlib\nlookup=importlib.import_module\nlookup(key)','UNRESOLVED_DYNAMIC'),
            ('__import__("fault_injection.b3.missing")','MISSING_RUNTIME'),
            ('from .position_view import view','MISSING_RUNTIME'),
            ('from . import service_unknown','MISSING_RUNTIME'),
            ('from importlib import import_module as f\nf("experiments.a")','DEV_IMPORT')]:
            self.setUp()
            self.files[self.path]+=code+'\n'
            with self.assertRaisesRegex(ValueError,reason):
                self.collect()

    def test_registrations(self):
        key='x.dist-info/entry_points.txt'
        for extra in ('dcatpfi-service=dcatpfi_tools.service_entry:host\n',
                      '[vllm.general_plugins]\ndcatpfi_service=dcatpfi_tools.service_native:register\n'):
            self.setUp()
            self.files[key]+=extra
            with self.assertRaisesRegex(ValueError,'ENTRY_SET'):
                self.collect()
        self.setUp()
        self.files.pop('dcatpfi_tools/service_dedicated_worker.py')
        with self.assertRaisesRegex(ValueError,'MISSING_RUNTIME:.*service_dedicated_worker'):
            self.collect()
        self.setUp()
        self.files.pop(self.entry)
        with self.assertRaisesRegex(ValueError,'MISSING_RUNTIME:.*worker_extension'):
            self.collect()
        self.setUp()
        self.files['dcatpfi_tools/effect_worker.py']='def dcat_effect(): pass\n'
        with self.assertRaisesRegex(ValueError,'MISSING_ALIAS'):
            self.collect()
        self.setUp()
        self.files['dcatpfi_tools/service_dedicated_gate.py']=''
        with self.assertRaisesRegex(ValueError,'MISSING_ENTRY'):
            self.collect()

    def test_payload_and_history(self):
        with self.assertRaisesRegex(ValueError,'SOURCE_DRIFT'):
            self.collect(**{self.path:'0'*64})
        files={'tools/untrusted_lab/tmp.py':'x','tests/test_verify.py':'z','other.py':'q'}
        earlier={'old.py':dict(decision='保留工具，禁止产品导入')}
        rows=inventory(files,earlier,{'other.py'})
        self.assertEqual({r['path'] for r in rows if r['forbidden']},
                         {'old.py','tools/untrusted_lab/tmp.py','tests/test_verify.py'})
        self.assertEqual(closure({'a':['b'],'b':['a','c'],'c':[]},'a'),['a','b','c'])
        with self.assertRaisesRegex(ValueError,'DEVELOPMENT_FILE'):
            inventory(files,earlier,{'tools/untrusted_lab/tmp.py'})

    def test_single_model_reader_and_its_builtin_inputs_belong_to_the_same_revision(self):
        module='fault_injection/b3/service_model_manifest.py'
        roles='fault_injection/b3/layer_roles.json'
        self.collect()  # Historical wheel and its own revision.
        with self.assertRaisesRegex(ValueError,'MISSING_MODEL_MANIFEST'):
            self.collect(**{module:sha(b'')})
        self.files[module]=''
        with self.assertRaisesRegex(ValueError,'MISSING_LAYER_ROLES'):
            self.collect()
        self.files[roles]='{}'
        self.collect()
        for path in (module,roles,'fault_injection/b3/projection_targets.json'):
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,'SOURCE_DRIFT'):
                self.collect(**{path:'0'*64})
        del self.files['fault_injection/b3/projection_targets.json']
        with self.assertRaisesRegex(ValueError,'MISSING_TARGET_PLAN'):
            self.collect()

    def test_contaminated_missing_source_and_unrelated_sibling(self):
        self.files[self.path]+='import dcatpfi_tools.reports\n'
        self.files['dcatpfi_tools/reports.py']='from .view import service_name\n'
        self.files['dcatpfi_tools/view.py']='service_name="off"\n'
        _,report=self.collect()
        self.assertIn('dcatpfi_tools.view',report['reachable'][COMMANDS['dcatpfi-registry']])
        self.files['dcatpfi_tools/view.py']+='import untrusted_lab.a\n'
        with self.assertRaisesRegex(ValueError,'DEV_IMPORT'):
            self.collect()

    def test_loop_and_relative_package(self):
        tree=ast.parse('for value in ("one","two"):\n __import__(value)\n')
        self.assertEqual([name for name,_,_ in references('x',tree)],['one','two'])
        tree=ast.parse('import_module(".m",package="tools")')
        self.assertEqual(list(references('x',tree)),[('tools.m',True,True)])

    def test_relative_sibling_must_ship_even_with_a_package_initializer(self):
        self.files['dcatpfi_tools/__init__.py']='legacy_constant=1\n'
        self.files[self.path]+='from . import legacy_constant\n'
        self.collect()  # No new modules are required of an older source revision.
        self.files[self.path]+='from . import effect_target as target\n'
        target='dcatpfi_tools/effect_target.py'
        self.files[target]='def mode(): pass\n'
        _,report=self.collect()
        self.assertIn('dcatpfi_tools.effect_target',report['reachable'][COMMANDS['dcat']])
        raw=self.files.pop(target)
        with self.assertRaisesRegex(ValueError,'MISSING_RUNTIME:.*effect_target'):
            self.collect(**{target:sha(raw.encode())})
