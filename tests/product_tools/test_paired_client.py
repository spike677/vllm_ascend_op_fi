"""Check the standalone paired client without contacting any service."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
from unittest import TestCase
from unittest.mock import patch
import zipfile

from dcatpfi_tools import service_dedicated_worker as worker, service_paired_commands as export
from tools.service_validation import paired_text_io
from tools.service_release.build_paired_accept import build
from tools.service_validation import paired_accept as client
import test_paired_commands as commands


class Client(TestCase):
    def setUp(self):
        self.base=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.software=dict(sha256='b'*64,version='unit')
        for obj in (client,export):
            self.enterContext(patch.object(obj,'installed_files',return_value=self.software))
        self.launch=self.enterContext(patch.object(client,'launch',side_effect=AssertionError))
        self.collect=self.enterContext(patch.object(paired_text_io,'run_one',side_effect=AssertionError))
        self.addCleanup(self.launch.assert_not_called)
        self.addCleanup(self.collect.assert_not_called)

    def export(self,task):
        self.enterContext(patch.dict(os.environ,commands.environment(task)))
        dest=self.base/task
        resident=task if worker.ep_resident() else None
        rows=commands.bound(task)
        export.export(dest,{r['public'] for r in rows},resident_task=resident)
        return dest,rows

    def options(self,dest,*opts,action='check'):
        return client.parser().parse_args([action,'--export',str(dest),'--installed',self.software['sha256'],
                                           '--output',str(self.base/'out'),*opts])

    def test_all_exports_static_only(self):
        count=0
        restart=0
        for task in commands.TASKS:
            dest,rows=self.export(task)
            got=client.run(self.options(dest))
            self.assertEqual(got['public'],sorted(r['public'] for r in rows))
            self.assertEqual(got['commands_sha256'],sha256((dest/'commands.json').read_bytes()).hexdigest())
            self.assertFalse(got['field_elf_proven'] or got['qualification_granted'])
            restart+=got['entry']=='RESTART_REQUIRED'
            count+=got['actions']
        self.assertEqual((count,restart),(132,2))

    def test_restart_rejected_before_serve(self):
        dest,rows=self.export(commands.names.RESIDENT_CODES)
        for action in ('collect','audit'):
            with self.assertRaisesRegex(ValueError,'COLLECT_RESTART_SEPARATE'):
                client.run(self.options(dest,'--public',rows[0]['public'],action=action))

    def test_archive_never_routes_to_activation(self):
        dest,rows=self.export('q4-dp-queries')
        with self.assertRaisesRegex(ValueError,'COLLECT_HELD'):
            client.run(self.options(dest,'--program','dcat','--receipts','old',action='audit-held'))
        with self.assertRaisesRegex(ValueError,'COLLECT_ONLY_HELD'):
            client.run(self.options(dest,'--replacement','old',action='collect'))
        dest,_=self.export(commands.names.RESIDENT_SCALES)
        with self.assertRaisesRegex(ValueError,'COLLECT_HELD'):
            client.run(self.options(dest,'--program','gdn-preflight','--receipts','old',action='audit-held'))

    def test_version_and_export(self):
        dest,_=self.export('q4-dp-queries')
        opts=self.options(dest)
        wire=dest/'commands.json'
        old=wire.read_bytes()
        for change in (old.replace(b'"version": "unit"',b'"version": "drift"'),
                       old.replace(b'{',b'{"version":"ambiguous",',1)):
            wire.write_bytes(change)
            with self.assertRaisesRegex(ValueError,'COLLECT_EXPORT'):
                client.run(opts)
        wire.write_bytes(old)
        path=dest/'paired.cfe'
        path.write_bytes(path.read_bytes().replace(b'enable m',b'enable #mechanism# m'))
        with self.assertRaisesRegex(ValueError,'FIELD_CFE_IDENTITY'):
            client.run(opts)

    def test_safe_failure_marker(self):
        refusal=client.failure('audit-held',ValueError('HELD_STOP'))
        self.assertEqual(refusal['reason'],'HELD_STOP')
        self.assertIn('keep_held',refusal['next_check'])
        for exc in (OSError('path'),ValueError('outside scope'),ValueError('A'*81)):
            report=client.failure('collect',exc)
            self.assertIsNone(report['reason'])
            self.assertFalse(report['qualification_granted'])
            self.assertIn('reconcile_all_workers',report['next_check'])

    def test_operation_scope(self):
        dest,rows=self.export('q4-dp-scales')
        with self.assertRaisesRegex(ValueError,'COLLECT_STATIC_ONLY'):
            client.run(self.options(dest,'--program','dcat'))
        opts=self.options(dest)
        opts.installed='d'*64
        with self.assertRaisesRegex(ValueError,'COLLECT_INSTALL'):
            client.run(opts)
        with self.assertRaisesRegex(ValueError,'COLLECT_TARGET'):
            client.run(self.options(dest,'--public','other','--run','x',action='audit'))
        with self.assertRaisesRegex(ValueError,'COLLECT_ARCHIVE'):
            client.run(self.options(dest,'--public',rows[0]['public'],'--run','x','--serve-argv','absent',
                                    action='audit'))

    def test_preflight_does_not_import_inference_or_service_control(self):
        client_file=self.base/'preflight.pyz'
        build(Path(__file__).resolve().parents[2]/'tools/service_validation',client_file)
        # Use only the product from this test's interpreter and the standalone
        # client. Even a development host with torch installed must pass.
        script="""import runpy, sys
root=sys.argv.pop(1)
sys.path.insert(0, root)
sys.modules.update(dict.fromkeys(('torch','vllm','dcatpfi_tools.service_dedicated_worker')))
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
        env={k:v for k,v in os.environ.items() if not k.upper().startswith(('PYTHON','DCAT','VLLM'))}
        observed=subprocess.run([sys.executable,'-I','-B','-S','-c',script,
            str(Path(worker.__file__).resolve().parents[1]),str(client_file),'check-model','--help'],
            cwd=self.base,env=env,capture_output=True,timeout=45)
        self.assertEqual(observed.returncode,0,observed.stderr[-600:])
        self.assertIn(b'--expected-sha256',observed.stdout)

    def test_client_splits_wheel_and_validation(self):
        root=Path(__file__).resolve().parents[2]/'tools/service_validation'
        a,b=self.base/'one.pyz',self.base/'two.pyz'
        build1=build(root,a)
        self.assertEqual(build1,build(root,b))
        self.assertEqual(a.read_bytes(),b.read_bytes())
        with self.assertRaises(FileExistsError):
            build(root,b)
        with zipfile.ZipFile(a) as packed:
            table=json.loads(packed.read('FILES.json'))
            for prereq in ('projection_manifest','paired_scope','artifact_comparison'):
                self.assertIn('tools/service_validation/'+prereq+'.py',table)
            self.assertEqual(set(packed.namelist()),set(table)|{'FILES.json'})
            for k,digest in table.items():
                self.assertEqual(sha256(packed.read(k)).hexdigest(),digest)
                self.assertTrue(k in ('__main__.py','tools/__init__.py') or
                                k.startswith('tools/service_validation/'))
        bad=self.base/'bad'
        bad.mkdir()
        (bad/'paired_accept.py').write_text('from tools.untrusted_lab import helper\n')
        with self.assertRaisesRegex(ValueError,'VALIDATION_DEVELOPMENT_IMPORT'):
            build(bad,self.base/'bad.pyz')
