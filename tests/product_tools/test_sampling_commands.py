"""Row 24's historical site key must not choose a different random process."""
import asyncio
import configparser
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock,patch

from dcatpfi_tools import service_socket
from dcatpfi_tools.b3_public_names import SAMPLING_COMPAT,service_commands,service_public_names,service_export_names
from dcatpfi_tools.records import section
from dcatpfi_tools.service_control import Controller
from fault_injection.b3.service_catalogue import SAMPLING_NAME,CONTRACTS,describe
from test_paired_commands import call,invoke,environment,bound
from tools.service_validation.paired_binding import _index_key
from tempfile import TemporaryDirectory
import unittest


COUNTER='sampling.repeat_counter'
NOISE='sampling.exponential_noise'


def commands(action,name):
    yield ['dcat',action,name]
    verb={'inject':'enable','query':'status','clean':'disable','show':'show'}[action]
    yield ['dcatpfi-registry',verb,section(name)]


class SamplingCommands(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ,dict(HOME=str(self.root),USERPROFILE=str(self.root),
                          DCAT_B3_OPERATIONS=str(self.root)),clear=True))
        self.enterContext(patch('dcatpfi_tools.service_install.check_owners'))

    def test_preselection_under_controller_lock(self):
        ctl=object.__new__(Controller)
        ctl.members=(7,2)
        ctl.gate=SimpleNamespace(quarantined=False)
        ctl.lock=asyncio.Lock()
        ctl.current=None
        ctl.resolve=AsyncMock(return_value={SAMPLING_NAME:dict(reason='STOP_BEFORE_ADMISSION')})
        def request(action,payload):
            self.assertEqual(action,'enable')
            return asyncio.run(ctl.command(action,payload))
        with patch.object(service_socket,'call',request):
            for role,actual in [('qkv',COUNTER),('index_query',NOISE)]:
                ctl.identity=[dict(rank=i,runtime=dict(model_role=role)) for i in ctl.members]
                for public in (COUNTER,NOISE,SAMPLING_COMPAT):
                    for argv in commands('inject',public):
                        with self.subTest(role=role,argv=argv):
                            ctl.resolve.reset_mock()
                            result=call(argv)
                            if actual==(NOISE if public==SAMPLING_COMPAT else public):
                                ctl.resolve.assert_awaited_once_with([SAMPLING_NAME])
                                self.assertEqual(result['reason'],'STOP_BEFORE_ADMISSION')
                            else:
                                ctl.resolve.assert_not_awaited()
                                self.assertEqual(result['code'],'SERVICE_SAMPLER_MISMATCH')
                                self.assertEqual(result['applicable_command'],actual)
            ctl.resolve.reset_mock()
            payload=dict(name=SAMPLING_NAME,owner='dcat-'+'b'*32)
            for fields in ({},dict(sampling=dict(service_commands()[NOISE]['sampling'],
                                                 semantic_version='3.0.0'))):
                self.assertEqual(request('enable',dict(payload,**fields))['code'],'SERVICE_SAMPLER_MISMATCH')
            ctl.identity[-1]['runtime']['model_role']='qkv'
            self.assertEqual(call(['dcat','inject',COUNTER])['code'],'SERVICE_SAMPLER_UNRESOLVED')
            ctl.resolve.assert_not_awaited()

    def test_legacy_status_and_expected_clean_follow_the_original_binding(self):
        owner='old'
        active=dict(owner=owner,name=SAMPLING_NAME,key=['run',owner,11,SAMPLING_NAME])
        seen=[]
        def request(action,payload):
            seen.append((action,payload))
            if action=='clean':
                return dict(exit_code=4,code='STOP_BEFORE_CLEAN')
            value=dict(owner=owner,recipe=describe(SAMPLING_NAME,'q4'))
            return dict(exit_code=0,service='run',active_key=active,identity=[dict(rank=4)],
                        ranks=[dict(rank=4,value=value)])
        with patch.object(service_socket,'call',request):
            for public in (COUNTER,NOISE,SAMPLING_COMPAT):
                for action in ('show','query','clean'):
                    for argv in commands(action,public):
                        with self.subTest(argv=argv):
                            seen.clear()
                            result=call(argv)
                            self.assertEqual(result['applicable_command'],COUNTER)
                            if public==NOISE:
                                self.assertEqual(result['code'],'SERVICE_SAMPLER_MISMATCH')
                                self.assertEqual(len(seen),1)
                            elif action=='clean':
                                self.assertEqual(seen,[('status',{}),('clean',dict(expected=active))])
                            else:
                                self.assertEqual(result['exit_code'],0)
                                self.assertEqual(len(seen),1)

    def test_explicit_cfe_and_historical_join(self):
        from tools.service_validation.static_image import check_cfe
        from tools.service_validation.field_readiness import verify_static_names
        target=self.root/'export.cfe'
        self.assertEqual(invoke(['dcatpfi-registry','export-cfe','--output',str(target)])[0],0)
        cfe=target.read_text(encoding='utf8')
        self.assertNotIn('mechanism = '+SAMPLING_COMPAT,cfe)
        for public in (COUNTER,NOISE):
            self.assertEqual(cfe.count('mechanism = '+public),1)
        cfg=configparser.ConfigParser(interpolation=None)
        cfg.read_string(cfe)
        prior={p for p,m in service_public_names().items() if m['internal_name'] in CONTRACTS}
        self.assertEqual(service_export_names(),prior-{SAMPLING_COMPAT}|{COUNTER,NOISE})
        routes=check_cfe(cfg,CONTRACTS,prior)
        legacy={name:service_public_names()[name]['internal_name'] for name in prior}
        proof=dict(roles=dict(public=legacy),cfe=len(legacy))
        verify_static_names(proof,legacy)
        proof.update(cfe=len(routes),cfe_public=routes)
        verify_static_names(proof,legacy)
        with self.assertRaisesRegex(ValueError,'CFE_MAP'):
            verify_static_names(dict(proof,cfe_public=legacy),legacy)
        cfg[section(COUNTER)]['mechanism']=NOISE
        with self.assertRaisesRegex(ValueError,'STATIC_CFE'):
            check_cfe(cfg,CONTRACTS,prior)
        cfg.remove_section(section(COUNTER))
        with self.assertRaisesRegex(ValueError,'STATIC_COUNT'):
            check_cfe(cfg,CONTRACTS,prior)
        with patch.dict(os.environ,environment('q4-dp-roles')):
            row,=[r for r in bound('q4-dp-roles') if 24 in r['rows']]
            self.assertEqual(row['public'],COUNTER)
            self.assertEqual(_index_key(row),SAMPLING_COMPAT)
            row['operation']['semantic_version']='3.1.0'
            with self.assertRaisesRegex(ValueError,'PAIRED_SAMPLER'):
                _index_key(row)

    def test_discovery_cannot_relabel_a_sampler(self):
        from test_discovery_report import startup,SHA
        from dcatpfi_tools.service_discovery_report import summarize,lines
        for width,actual,other in ((2,COUNTER,NOISE),(8,NOISE,COUNTER)):
            raw=asyncio.run(startup(width))
            report=summarize(raw,service_commands(),SHA,row=24)
            variants=report['variants']
            self.assertEqual(set(variants),{COUNTER,NOISE})
            self.assertEqual(variants[actual]['declared_variant'],service_commands()[actual]['sampling'])
            self.assertNotIn('declared_variant',variants[other])
            self.assertEqual(variants[other]['positions'],[])
            self.assertIn('显式选择 '+actual,' '.join(lines(report,False)))
            report=summarize(raw,service_commands(),'a'*64,row=24)
            self.assertFalse(any(v.get('declared_variant') for v in report['variants'].values()))
            self.assertFalse(report['qualification_granted'] or report['control_enabled'])
