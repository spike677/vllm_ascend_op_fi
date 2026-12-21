"""Exercise both installed command parsers and the live row-24 display."""
from contextlib import redirect_stdout
import io
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_entry, service_socket
from dcatpfi_tools.b3_public_names import SAMPLING_COMPAT, service_commands
from fault_injection.b3.service_catalogue import SAMPLING_NAME, describe
from test_paired_commands import call, invoke
from test_sampling_commands import COUNTER, NOISE, commands


class SamplingExportParity(unittest.TestCase):
    def setUp(self):
        directory=self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ,dict(HOME=directory,USERPROFILE=directory,
                                                   DCAT_B3_OPERATIONS=directory),clear=True))
        self.enterContext(patch('dcatpfi_tools.service_install.check_owners'))
        self.enterContext(patch.object(service_socket,'call',self.request))
        self.active=dict(owner='held',name=SAMPLING_NAME,key=['boot','held',11,SAMPLING_NAME])
        self.seen=[]

    def request(self,action,payload):
        self.seen.append((action,payload))
        if action=='clean':
            return dict(exit_code=4,code='STOP_BEFORE_CLEAN')
        self.assertIn(action,('list','inspect','status'))
        ranks=[]
        for rank,model in zip((4,7,1,3),self.models,strict=True):
            value=dict(owner='held',recipe=describe(SAMPLING_NAME,model),supported=True,
                       targets=[dict(name='sampler')],environment=dict(state='available_unvalidated'))
            if action=='list':
                value=dict(recipes={SAMPLING_NAME:value})
            ranks.append(dict(rank=rank,value=value))
        return dict(exit_code=0,service='boot',active_key=self.active,ranks=ranks,
                    identity=[dict(rank=r['rank']) for r in ranks])

    def test_help_advertises_explicit_versions_and_legacy_enable_semantics(self):
        for registry in (True,False):
            stream=io.StringIO()
            with patch('sys.argv',['tool','--help']),redirect_stdout(stream),self.assertRaises(SystemExit) as exc:
                service_entry.run(registry)
            self.assertEqual(exc.exception.code,0)
            help_text=' '.join(stream.getvalue().split())
            for public in (COUNTER,NOISE):
                self.assertIn(public,help_text)
                self.assertIn(service_commands()[public]['sampling']['semantic_version'],help_text)
            self.assertIn(SAMPLING_COMPAT+' 仅按 '+NOISE+' 开启',help_text)
            self.assertEqual(self.seen,[])

    def test_live_catalogue_and_alias_report_the_same_operation(self):
        for model,actual in (('q4',COUNTER),('v41',NOISE)):
            self.models=[model]*4
            expected=service_commands()[actual]['sampling']
            for argv in (['dcat','list','--row','24'],['dcatpfi-registry','list','--class','row24']):
                self.assertEqual(set(call(argv)['public_catalogue']),{COUNTER,NOISE})
            for argv in commands('show',SAMPLING_COMPAT):
                reply=call(argv)
                self.assertEqual(reply['source_metadata']['alias_of'],NOISE)
                self.assertEqual(reply['reported_sampling'],expected)
                self.assertNotIn('bound_sampling',reply)
                code,text=invoke(argv)
                self.assertEqual(code,0)
                self.assertTrue(text.startswith(actual+' · '),text)
                self.assertIn('位置：采样器 · 1 个位置',text)
            for argv in commands('query',SAMPLING_COMPAT):
                self.assertEqual(call(argv)['bound_sampling'],expected)

    def test_disagreement_never_identifies_an_operation_or_disables_expected_cleanup(self):
        self.models=['q4','q4','v41','v41']
        for public in (COUNTER,NOISE,SAMPLING_COMPAT):
            for action in ('show','query'):
                for argv in commands(action,public):
                    reply=call(argv)
                    self.assertEqual((reply['exit_code'],reply['code']),(4,'SERVICE_SAMPLER_UNRESOLVED'))
                    self.assertIsNone(reply.get('bound_sampling'))
        for argv in commands('clean',SAMPLING_COMPAT):
            self.seen.clear()
            reply=call(argv)
            self.assertEqual(self.seen,[('status',{}),('clean',dict(expected=self.active))])
            self.assertIsNone(reply['bound_sampling'])
            self.assertEqual(reply['code'],'STOP_BEFORE_CLEAN')
