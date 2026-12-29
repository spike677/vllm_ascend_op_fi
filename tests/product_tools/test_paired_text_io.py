"""Replay both installed entry functions and four actual CPU Worker bindings.

Only the communication medium, device kernels and native service are simulated.
"""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_entry
from tools.service_validation import paired_text_io as cli, paired_q4
import test_tp_execution as tp


class Collect(unittest.TestCase):
    def setUp(self):
        self.install(tp.Entry)

    def install(self,kind):
        case=self.case=kind()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.cfg=case.variant(case.names[0])
        self.root=case.root
        self.out=self.root/'text-checks'
        self.sock=self.root/'control'
        self.sock.touch()
        cli._write(self.root/'start-0',case.view)
        self.mutex=threading.Lock()
        self.commands=[]
        self.enterContext(patch.object(cli,'installed_files',lambda:dict(sha256=case.settings['installed'])))
        self.enterContext(patch.object(cli.paired_commands.commands,'installed_files',lambda:dict(
            version='test',sha256=case.settings['installed'])))
        self.enterContext(patch.object(cli.service_socket,'address',return_value=self.sock))
        self.enterContext(patch.object(cli.service_socket,'call',case.request))
        self.enterContext(patch.object(cli,'_script',lambda p:self.root/p))
        self.enterContext(patch.object(cli.subprocess,'run',self.command))
        self.enterContext(patch.object(cli,'_request',self.answer))

    def command(self,cmd,*,cwd,env=None,**kw):
        if cmd[1]=='export-cfe':
            self.assertEqual(cwd,self.out)
            env={}
        else:
            self.assertEqual(str(cwd),env['DCAT_B3_OPERATIONS'])
            self.assertEqual(cwd.parent,self.out)
        self.assertEqual(Path(cmd[0]).parent,self.root)
        self.commands.append(cmd[1])
        stdout=io.StringIO()
        with redirect_stdout(stdout),patch.object(sys,'argv',cmd),patch.dict(os.environ,env),patch(
                'dcatpfi_tools.service_install.check_owners'):
            code={'dcat':service_entry.dcat,'dcatpfi-registry':service_entry.registry}[Path(cmd[0]).name]()
        return NS(returncode=code,stdout=stdout.getvalue().encode())

    def answer(self,port,body):
        self.assertEqual(port,self.cfg['expected']['port'])
        payloads=cli.paired_text.bodies(self.cfg['variant'],True)
        i,=[n for n,data in payloads.items() if data==body]
        with self.mutex:
            self.case.infer('raw',cli.visual_cases.ENDPOINT,[(i,body)])
            return json.dumps(self.case.files['raw'][0]['response']).encode()

    def collect(self,program='dcat'):
        with cli._Local(**self.cfg,program=program).collect() as transport:
            return cli.paired_text.execute_entry(transport,**self.cfg,program=program)

    def test_collect(self):
        for program in ('dcat','dcatpfi-registry'):
            self.assertTrue(self.collect(program)['state_restored'])
        review=paired_q4.review(lambda k:cli.read_record(self.out/(k+'.json')),**self.cfg)
        self.assertEqual(review['tp'],self.case.groups)
        self.assertFalse(review['field_elf_proven'] or review['qualification_granted'])
        self.assertEqual(len(list(self.out.glob('*.raw'))),36)
        with self.assertRaisesRegex(ValueError,'ALREADY_COLLECTED'):
            self.collect()
        for name in ('export-cfe','list','inject','clean','enable','disable'):
            self.assertEqual(self.commands.count(name),1)
        self.assertFalse((self.root/'isolated').exists())

    def test_admission_and_root_drift(self):
        t=cli._Local(**self.cfg,program='dcat')
        cli._write(self.root/'start-1',self.case.view)
        with self.assertRaisesRegex(ValueError,'REGISTRATION_DRIFT'),t.collect():
            self.fail()
        self.assertFalse(self.commands)
        (self.root/'start-1').unlink()
        p=self.root/'start-0'
        p.write_text('{}')
        t.claimed=True
        with self.assertRaisesRegex(ValueError,'INSTANCE_DRIFT'):
            t.isolate()
        self.assertFalse((self.root/'isolated').exists())

    def test_changed_raw_response(self):
        self.collect()
        self.collect('dcatpfi-registry')
        raw=next(self.out.glob('cfe-*-wave-0-0.raw'))
        raw.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'PAIRED_REPLAY_HTTP'):
            cli.replay(self.out,records=cli.paired_commands.commands.records(
                set(cli.service_public_names())),**self.cfg)

    def test_no_reissue_on_lost_receipt(self):
        def lose(cmd,**kw):
            result=self.command(cmd,**kw)
            if cmd[1]=='inject':
                result.stdout=b''
            return result
        with patch.object(cli.subprocess,'run',lose),self.assertRaisesRegex(ValueError,'CLI_RECEIPT'):
            self.collect()
        self.assertEqual(self.commands.count('inject'),1)
        self.assertNotIn('clean',self.commands)
        self.assertTrue((self.root/'isolated').exists())

    def test_changed_commands_are_not_recreated(self):
        self.collect()
        file=self.out/'field'/'paired.cfe'
        file.write_bytes(file.read_bytes().replace(b' enable ',b' enable #mechanism# '))
        with self.assertRaisesRegex(ValueError,'FIELD_CFE_IDENTITY'):
            self.collect('dcatpfi-registry')
        self.assertNotIn('enable',self.commands)
        self.assertEqual(self.commands.count('export-cfe'),1)

    def test_stop_after_claim(self):
        with cli._Local(**self.cfg,program='dcat').collect():
            with self.assertRaises(FileExistsError):
                self.collect()
            self.assertFalse((self.root/'isolated').exists())


class AllEntries(unittest.TestCase):
    install=Collect.install
    command=Collect.command
    answer=Collect.answer
    collect=Collect.collect

    def test_17_rows_and_distinct_mlp(self):
        import test_text_execution, test_roles_execution, test_head_execution
        import test_attention_execution, test_cache_execution
        from fault_injection.b3.service_head_replica import NONFINITE_NAME
        rows=set()
        for kind in (test_text_execution.Entry,test_cache_execution.Entry,test_roles_execution.Entry,
                     test_head_execution.TestHeadExecution,test_attention_execution.Entry,tp.Entry):
            with self.subTest(case=kind.__module__):
                try:
                    self.install(kind)
                    for name in self.case.names:
                        self.cfg=self.case.variant(name)
                        if kind is test_head_execution.TestHeadExecution:
                            for runner in self.case.case.runners:
                                runner.processor.sentinel=name==NONFINITE_NAME
                        for program in ('dcat','dcatpfi-registry'):
                            cycle=self.collect(program)
                            self.assertTrue(cycle['state_restored'] and cycle['triggered'],name)
                        both=cli.replay(self.out,records=cli.paired_commands.commands.records(
                            set(cli.service_public_names())),**self.cfg)
                        self.assertTrue(both['raw_verified'])
                        self.assertEqual(len(both['cycles']),2)
                        rows.update(cli.service_public_names()[self.cfg['public']]['source_rows'])
                    self.assertEqual(self.commands.count('list'),1)
                finally:
                    self.doCleanups()
        self.assertEqual(rows,{7,6,18,22,30,14,15,40,41,3,12,19,23,24,39,26,28,38})
