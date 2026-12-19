"""Isolated startup diagnosis. No discovery option may submit control work."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dcatpfi_tools import b3_cli, service_discovery
from dcatpfi_tools.service_discovery_report import summarize, lines
from dcatpfi_tools.service_replicas import ReplicaDiscovery
from dcatpfi_tools.b3_public_names import service_public_names
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_projection_binding import stamp
from test_service_replicas import MockCore


PUBLIC = 'weight.requant_bias'
CAT = {PUBLIC:service_public_names()[PUBLIC]}
NAME = CAT[PUBLIC]['internal_name']
SHA = '3'*64


async def startup(width):
    profile = 'v41' if width==8 else 'q4'
    with patch.dict(os.environ, DCAT_SERVICE_PROFILE=profile, DCAT_DISCOVERY_RUN_ID='c'*32), \
            patch('fault_injection.b3.service_worker.software',return_value={'sha256':'digest'}):
        core=MockCore(width)
        core.args.api_server_count=1
        core.args.middleware.insert(0,'business.Middleware')
        service_discovery.validate(core.args)
        local=ReplicaDiscovery(core, core.args)
        await local.start()
        raw=await service_discovery.snapshot(local,[NAME],phase='startup')
        for row in raw['identity']:
            row['software']['sha256']=SHA
        return json.loads(json.dumps(raw))


def inventory(raw):
    for rank, x in zip(raw['sites'], raw['identity'], strict=True):
        path='model.layers.2.self_attn.indexer.wq_b'
        records=[dict(role='index_query',layer=2,path=path,logical=path),
                 dict(role='query',layer=3,logical='model.layers.3.self_attn.wq_b',reason='PACKING')]
        selection=fingerprint(dict(plan=SHA,profile='v41',scope='public_candidate_not_field',
                                   roles=[('index_query',2),('query',3)]))
        binding=fingerprint(dict(epoch=x['boot'],identity=stamp(x),selection=selection,records=records))
        links=dict(selection=selection,manifest=SHA,binding=binding,declared=2,referenced=1)
        rank['projection_inventory']=dict(**links,profile='v41',executable=False,modules=1,
             artifact_scope='public_candidate_not_field',calls_observed=False,
             selected=2,qualification_granted=False,records=records)
        rank['sites'][NAME]=dict(**links,candidate_only=False,reason='READ_ONLY_PROJECTION_INVENTORY')


class DiscoveryReport(unittest.IsolatedAsyncioTestCase):
    async def test_sampling_declarations_are_not_worker_hits(self):
        name='sampling.noise_bias'
        for width,expected in ((2,'repeat_counter@3.0.0'),(8,'exponential_noise@3.1.0')):
            raw=await startup(width)
            cat={name:service_public_names()[name]}
            report=summarize(raw,cat,SHA)
            self.assertEqual(report['variants'][name]['stage'],'missing')
            self.assertIn(expected,' '.join(lines(report,True)))
            other=summarize(raw,cat,'a'*64)
            self.assertNotIn('declared_variant',other['variants'][name])
            self.assertNotIn(expected,' '.join(lines(other,True)))

    async def test_real_group_order_and_both_engines(self):
        for width in (1,2,8):
            raw=await startup(width)
            for row in raw['sites']:
                row['sites'][NAME].update(candidate_only=True,site='model.layers.3.shared')
            result=summarize(raw,CAT,'9'*64)
            self.assertEqual(result['engines'],[1,0])
            self.assertEqual(list(result['workers']),raw['members'])
            self.assertEqual(len(result['workers']),2*width)
            self.assertEqual(result['variants'][PUBLIC]['positions'],['model.layers.3.shared'])
            self.assertFalse(result['qualification_granted'] or result['control_enabled'])
            self.assertFalse(result['same_implementation'])
            self.assertFalse(result['calls_observed'])
            self.assertTrue(any('回执与本机' in s for s in lines(result,True)))

    async def test_recovery_disclosure_does_not_select_or_authorize(self):
        for width in (1,2,8):
            raw=await startup(width)
            result=summarize(raw,CAT,SHA)
            choice=result['recovery_options'][PUBLIC]
            self.assertEqual(choice['mode'],'weight')
            self.assertEqual(choice['snapshot']['static_scope'],'UNVERIFIED')
            self.assertIsNone(choice['snapshot']['all_workers_bytes'])
            self.assertIsNone(choice['selected_strategy'])
            for k in ('recovery_proven','automatic_fallback','release_authorized','control_enabled'):
                self.assertIs(choice[k],False)
            display='\n'.join(lines(result,False))
            policy=choice['full_scope']
            if width==8:
                self.assertEqual(policy['strategy'],'NATIVE_RELOAD_PENDING')
                self.assertTrue(policy['requires_no_write_control'])
                self.assertIn('暂停',display)
                self.assertNotIn('RESTART_REQUIRED',display)
            else:
                self.assertEqual(policy['strategy'],'RESTART_REQUIRED')
                self.assertTrue(policy['dedicated_only'] and policy['requires_restart_authorization'])
                self.assertFalse(policy['release_after_clean'] or policy['counts_as_online_clean'])
                self.assertIn('clean 后仍须隔离',display)
                self.assertIn('不计在线 clean',display)

    async def test_temporary_input_does_not_require_reload_or_restart(self):
        raw=await startup(2)
        started=summarize(raw,service_public_names(),SHA,row=9)
        self.assertEqual(started['recovery_options'],{})
        self.assertNotIn('RESTART_REQUIRED','\n'.join(lines(started,True)))

    async def test_no_elevation_or_stale_startup(self):
        good=await startup(2)
        for mode in ('missing','boot','tp','unknown','permission','inner','api','phase','engine'):
            raw=deepcopy(good)
            r=raw['sites'][-1]
            if mode=='missing':raw['status'].pop()
            if mode=='boot':r['boot']='stale'
            if mode=='tp':raw['tp_groups']['0'].reverse()
            if mode=='unknown':raw['status'][1]['binding']='pending'
            if mode=='permission':r['sites'][NAME]['permit']='foreign'
            if mode=='inner':r['sites'][NAME].update(site='linear',rank=raw['members'][0])
            if mode=='api':raw['frontend']['api_count']=2
            if mode=='phase':raw['phase']='shutdown'
            if mode=='engine':raw['frontend']['engines']=[0,0]
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                summarize(raw,CAT,SHA)

    async def test_inventory_checks_records_per_worker(self):
        raw=await startup(8)
        inventory(raw)
        result=summarize(raw,CAT,SHA)
        self.assertEqual(len(result['inventory']),16)
        self.assertEqual(result['variants'][PUBLIC]['stage'],'inventory')
        self.assertEqual(result['variants'][PUBLIC]['positions'],[])
        bad=raw['sites'][-1]['projection_inventory']
        bad['records'][0]['path']='wrong'
        with self.assertRaisesRegex(ValueError,'INVENTORY_BINDING'):
            summarize(raw,CAT,SHA)

    async def test_does_not_combine_unequal_bindings(self):
        raw=await startup(2)
        for r in raw['sites']:
            r['sites'][NAME].update(site='branch'+str(r['engine']), candidate_only=True)
        item=summarize(raw,CAT,SHA)['variants'][PUBLIC]
        self.assertFalse(item['positions'])
        self.assertEqual(item['stage'],'unresolved')
        self.assertEqual(len(item['workers']),4)

    async def test_command_no_transport_or_ledger(self):
        raw=await startup(2)
        with tempfile.TemporaryDirectory() as work, \
                patch.dict(os.environ,DCAT_B3_OPERATIONS=work), \
                patch('dcatpfi_tools.service_install.installed_files',return_value=dict(sha256=SHA)), \
                patch.object(b3_cli,'record_result') as ledger, redirect_stdout(io.StringIO()) as output:
            path=Path(work)/'startup.json'
            def no_service(*args):
                self.fail('service called')
            for args in (['list','--row','2'],['show',PUBLIC]):
                path.write_text(json.dumps(raw))
                self.assertEqual(b3_cli.main(args+['--discovery',str(path)],transport=no_service,names={PUBLIC}),0)
            path.write_text('{"phase":1,"phase":2}')
            self.assertEqual(b3_cli.main(['list','--discovery',str(path)],transport=no_service,names={PUBLIC}),4)
            ledger.assert_not_called()
            self.assertIn('DP2_DUPLICATE_FIELD',output.getvalue())
            self.assertIn('单 API',output.getvalue())

    def test_diagnostics_cannot_control(self):
        for args in (['inject',PUBLIC],['clean',PUBLIC],['query'],['list',PUBLIC]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                b3_cli.parse(args+['--discovery','file'])
        self.assertFalse(hasattr(b3_cli.parse(['show',PUBLIC]),'discovery'))
