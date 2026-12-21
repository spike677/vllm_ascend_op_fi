"""Per-deployment symbols, archive identity, and byte-level export checks."""
from copy import deepcopy
from hashlib import sha256
import json
import os
import unittest
from unittest.mock import patch

from tools.service_validation.paired_binding import operator_path, starts
from tools.service_validation import paired_impact as impact
from dcatpfi_tools import service_paired_commands
from dcatpfi_tools.service_paired_commands import render
from test_paired_commands import bound, environment


class _Locations:
    """Collect the requested symbols without importing arbitrary old code."""
    def __init__(self):
        self.functions={}

    def references(self,names):
        result=names.split()
        self.functions.update(dict.fromkeys(result))
        return result


class RoleMapping(unittest.TestCase):
    def row(self, task, mode):
        with patch.dict(os.environ,environment(task),clear=True):
            result,=[r for r in bound(task) if r['operation']['mode']==mode]
        return result

    def select(self,task,mode):
        return operator_path(_Locations(),{'functions':{}},self.row(task,mode))

    def test_reader_is_selected_at_the_consumer(self):
        regular=self.select('q4-dp-queries','previous')
        expert=self.select('q4-ep-stack','previous')
        self.assertEqual(regular['calculation'],['projection:transform_projection'])
        self.assertEqual(expert['calculation'],['expert_packets:previous_call'])
        self.assertNotIn('~ep_temporary:PacketSession.dispatch',expert['context'])
        self.assertIn('~ep_temporary:PacketSession.prepare_packet',expert['context'])
        self.assertNotIn('qsa_production:QsaProduction.qmm',expert['context'])
        self.assertIn('qsa_production:QsaProduction.qmm',regular['context'])
        self.assertIn('!quant_squeeze:_encode',self.select('q4-dp-queries','shared_int8')['calculation'])
        self.assertEqual(self.select('q4-ep-stack','shared_int8')['calculation'],['!quant_squeeze:shared_codes'])

    def test_snapshot_and_restart_are_separate(self):
        linear=self.select('q4-dp-scales','weight_scale')
        self.assertIn('persistent_write:linear_target',linear['calculation'])
        self.assertIn('projection_snapshots:SnapshotSet.restore',linear['context'])
        row=self.row('q4-ep-resident-scales','weight_scale')
        entry=dict(dedicated_command=row['public'],task=row['task'],writer=['write'],calculation=['peak'])
        m={'functions':{'peak':{}},'expert_links':dict(common=[],dedicated={'functions':[]},weight_scale=entry)}
        expert=operator_path(_Locations(),m,row)
        self.assertEqual(expert['calculation'],['peak'])
        self.assertIn('expert_encoding:scale_words',expert['context'])
        self.assertNotIn('expert_w8:targets',expert['context'])
        self.assertNotIn('projection_snapshots:SnapshotSet.restore',expert['context'])
        for wrong in (dict(row,recovery='BOUNDED_SNAPSHOT'),
                      dict(row,target_filter={'module_glob':'*.self_attn.*'}),
                      dict(row,operation=dict(row['operation'],gain=64.0))):
            with self.assertRaises(ValueError):
                operator_path(_Locations(),m,wrong)

    def test_reader_and_recovery_exclusions(self):
        row=self.row('q4-dp-cache','alias_lost_update')
        def path(item):
            v=dict(item['operation'],public=item['public'],name=item['internal'],calculation=[],
                   model_adapter=[],shared_adapter=[])
            m=dict(models={'q4':[{'variants':[v]}]},functions={})
            return operator_path(_Locations(),m,item)
        alias=path(row)
        self.assertEqual(alias['kind'],'state_transition')
        self.assertIn('cache_replica:_Readback.prove',alias['context'])
        self.assertNotIn('qsa_cache:QsaCache.packed',alias['context'])
        with self.assertRaises(ValueError):
            path(self.row('q4-dp-cache','tail_column'))

    def test_derived_docs_cannot_change_the_original_command(self):
        doc={'task':'q4-dp-persistent','profile':'isolated-q4-2x2'}
        with patch.dict(os.environ,environment(doc['task']),clear=True):
            doc['commands']=bound(doc['task'])
        raw=render(doc['commands'])
        doc['cfe_sha256']=sha256(raw).hexdigest()
        commands=(json.dumps(doc,indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode()
        doc.update(literal=raw.decode(),export={'cfe_sha256':doc['cfe_sha256']},
                   commands_sha256=sha256(commands).hexdigest())
        for row in doc['commands']:
            row['actual_84']={'elf':None}
        binding=dict(exports=[doc],profile=doc['profile'],planning=starts([doc]))
        self.assertEqual(len(impact.verify_exports(binding)),2)
        for k,v in (('task','q4-dp-scales'),('recovery','RESTART_REQUIRED'),
                    ('actual_84',{'elf':True}),('target_filter',{})):
            changed=deepcopy(binding)
            changed['exports'][0]['commands'][0][k]=v
            with self.assertRaises(ValueError):
                impact.verify_exports(changed)

    def test_no_cross_archive_completion(self):
        row=self.row('q4-dp-queries','previous')
        key=(row['task'],row['public'])
        row['historical_only']=[dict(archive='first',wheel='wheel',source='r',topology='tp',
                                       semantic_version=None,matching_version=None)]
        entry=dict(observed=row['operation'],internal=row['internal'],public=row['public'],
                   target_filter=row['target_filter'])
        run=dict(source='r',wheel='wheel',archive='first',task=row['task'],combinations=[entry],
                 actual_84=False,qualification_granted=False,field_elf_proven=False)
        prior=dict(runs={'r':run},with_prior=1,without_prior=[],combinations=1)
        refs,missing=impact.history({key:row},prior)
        self.assertFalse(missing)
        self.assertEqual(refs[key]['first','wheel']['version'],row['operation']['semantic_version'])
        for changed in (dict(run,archive='later'),dict(run,wheel='other'),
                        dict(run,combinations=[dict(entry,target_filter={})]),
                        dict(run,combinations=[entry,entry])):
            with self.assertRaises(ValueError):
                impact.history({key:row},dict(prior,runs={'r':changed}))

    def test_unchanged_operation_never_masks_a_changed_consumer(self):
        diff=impact.assessment({'calculation':['a'],'reader':['b'],'recovery':['c']},
                               {'b':{'status':'unresolved'},'c':{'status':'same_function_changed_module'}})
        self.assertEqual(diff['review'],['reader','recovery'])
        self.assertNotIn('qualification_granted',diff)

class JoinedCounts(unittest.TestCase):
    def test_latest_only_and_independent_groups(self):
        run=dict(members=[9,1,8,4],boots=['a','b','c','d'],tp=[[9,1],[8,4]],
                 ep=[[9,1,8,4] for _ in range(4)],software='installed',wheel='artifact',
                 service='a1',api_count=1,same_installation=True,review_sha256='old')
        def sample(h):
            return dict(attempts=h,hits=h,skips=0,consumed=h,failed=0,readers=h,reader=None)
        def wave(n):
            return [sample(x) for x in (n,n,0,0)]
        def proof(i,name):
            return dict(program=name,audit=True,bytes_verified=True,generation=i,
                        source_prefix=name,waves=[wave(1),wave(5)])
        pair=dict(cycles=[proof(1,'dcat'),proof(2,'dcatpfi-registry')],reader_contract='declared')
        def capture(r=run,entry=pair):
            return impact.evidence_counts(r,entry,implementation='installed',wheel='artifact')
        view=capture()
        self.assertEqual(view['members'],[9,1,8,4])
        self.assertEqual(view['tp'],[[9,1],[8,4]])
        self.assertEqual([x['consumed'] for x in view['endpoints']['dcat']['final_query']],[5,5,0,0])
        for bad in (dict(run,tp=[[9,1],[1,4]]),dict(run,boots=['a','b','c','a']),
                    dict(run,wheel='other'),dict(run,software='other'),dict(run,tp=[[9,1],[]])):
            with self.assertRaises(ValueError):
                capture(bad)
        stale=deepcopy(pair)
        stale['cycles'][1]['waves'][-1].pop()
        with self.assertRaisesRegex(ValueError,'PRIOR_MEMBERS'):
            capture(entry=stale)
        with self.assertRaisesRegex(ValueError,'PRIOR_PROGRAMS'):
            capture(entry=dict(pair,cycles=pair['cycles'][:1]))

    def test_preserve_ordered_tp_and_ep_rosters(self):
        members=[7,3,11,5]
        teams=[[7,3],[11,5]]
        ep=[3,5,7,11]
        run=dict(members=members,boots=list('abcd'),tp=teams,ep=[ep]*4)
        self.assertEqual(impact._ordered_teams(run),teams)
        for swapped in ([[3,7],[11,5]],teams[::-1],[[7,11],[3,5]],[[7,3,11,5],[]]):
            with self.subTest(tp=swapped),self.assertRaisesRegex(ValueError,'PRIOR_TEAMS'):
                impact._ordered_teams(dict(run,tp=swapped))
        for bad in (ep[::-1],ep[:-1],[3,5,7,91],None):
            with self.subTest(group=bad),self.assertRaisesRegex(ValueError,'PRIOR_EP'):
                impact._ordered_teams(dict(run,ep=[ep,ep,ep,bad]))
        for groups in ([[7,11],[3,5],[7,11],[3,5]],[None]*4):
            self.assertEqual(impact._ordered_teams(dict(run,ep=groups)),teams)

    def test_late_hit_and_idle_group_do_not_borrow_counts(self):
        def sample(h,c):
            return dict(attempts=c,hits=h,consumed=c,skips=c-h,failed=0,readers=c)
        def wave(h,c):
            return [sample(h,c),sample(0,c),sample(0,0),sample(0,0)]
        waves=[wave(0,1),wave(1,3),wave(1,4)]
        teams=[[9,1],[8,4]]
        evidence=impact._increments(waves,teams)
        self.assertEqual(evidence[0][0],dict(rank=9,hit_queries=[1],consumption_queries=[0,1,2]))
        self.assertEqual(evidence[0][1],dict(rank=1,hit_queries=[],consumption_queries=[0,1,2]))
        self.assertTrue(all(not m['hit_queries'] and not m['consumption_queries'] for m in evidence[1]))
        for invalid in (dict(failed=1),dict(hits=True),dict(attempts=2),dict(readers=-1),
                        dict(consumed=0),dict(skips=4)):
            drift=deepcopy(waves)
            drift[1][0].update(invalid)
            with self.subTest(value=invalid),self.assertRaisesRegex(ValueError,'PRIOR_COUNTS'):
                impact._increments(drift,teams)

    def test_one_scale_name_three_scopes(self):
        def item(task,*observations):
            return dict(task=task,public='weight.scale_corruption',parent={'row':21},
                        receipts=[dict(observed=dict(same_installation=val)) for val in observations])
        records=[item('q4-dp-scales',False,True),item('q4-dp-persistent',False),
                 item('q4-ep-resident-scales')]
        summary=impact.summarize(records)
        self.assertEqual(summary['public_count'],1)
        self.assertEqual(summary['row_scopes'],[
            dict(row=21,combinations=3,same_installation=1,prior_only=1,no_receipt=1)])
        self.assertEqual(summary['without_original'],[['q4-ep-resident-scales','weight.scale_corruption']])

    def test_blue_stack_is_not_column_dispatch(self):
        paths=impact.stack_paths(_Locations())
        self.assertIn('~ep_temporary:PacketSession.dispatch',paths['blue_tp1'])
        self.assertIn('~ep_scale:LayerHooks.visit',paths['stack_shared'])
        self.assertIn('~ep_stack_call:ColumnLayerSession.source',paths['field_tp_columns_wire'])
        self.assertFalse(set(paths['blue_tp1']) & set(paths['field_tp_columns_wire']))


def startup_view(*, persistent=False, fused=(), joint=False):
    """Capture real local inventories without requesting a grant or a forward pass."""
    import test_combined_session as local
    from test_paired_q4 import Service
    from dcatpfi_tools import service_combined as product
    from dcatpfi_tools.service_dedicated import record_persistent_startup
    from types import SimpleNamespace as NS
    from dcatpfi_tools.service_replicas import capture_id
    from dcatpfi_tools.service_dedicated_gate import ANOMALY, ENTRY

    run = os.environ['DCAT_DISCOVERY_RUN_ID']
    front = dict(profile='q4', width=2, run=run, port=19181, api_count=1, api_index=0,
                 engines=[0, 1], lb='internal')
    ingress = dict(cli=[ANOMALY, ENTRY], outer_to_inner=[ENTRY, ANOMALY])
    view = dict(frontend=front, api_pid=1, api_boot='d'*32, phase='startup',
                operation=capture_id(front, 'startup'), dedicated=True, control_enabled=False,
                plugin=False, bindings=False, qualification_granted=False, calls_observed=False,
                dedicated_ingress=dict(ingress, runtime_checked=True), tp_groups={}, members=[],
                identity=[], sites=[], status=[])
    build = local.linear.Prebound.build
    reports = []

    def configured(*args):
        rig, site = build(*args)
        rig.runner.vllm_config.model_config.max_model_len = 1048576
        return rig, site

    for engine in front['engines']:
        for shard in range(front['width']):
            worker = local.Combined()
            try:
                with patch.object(local, 'MockCore', Service), patch.object(local.linear.Prebound, 'build', configured):
                    worker.build(engine, shard, declared=True, fused=fused, joint=joint)
                # A fully merged QSA has a real inventory but no linear hooks.
                pair = product.Pair(worker.linear, worker.e.target.inventory)
                identity = pair.linear.identity
                if persistent:
                    w = NS(_dcat_producers=worker.e.target.inventory, model_runner=pair.linear.runner,
                           _dcat_service_identity=identity, _dcat_projection_cache=(pair.linear.cache, None))
                    reports.append(product.persistent_startup(w))
                view['identity'].append(identity)
                view['members'].append(identity['rank'])
                view['tp_groups'][engine] = identity['tp']
                stamp = dict(rank=identity['rank'], boot=identity['boot'], run=run, engine=engine, ok=True)
                sites = {}
                for name in product.SUPPORTED:
                    report = pair.receipt(name)
                    sites[name] = dict(report, site=product.site(name), witness=report['binding'],
                                       reason='ValueError SERVICE_READ_ONLY')
                view['sites'].append(dict(stamp, stage='resolve', sites=sites))
                view['status'].append(dict(stamp, stage='status', binding=None, trace=None,
                                           report=dict(idle=True, pins=0)))
            finally:
                worker.doCleanups()
    discovery = NS(front=front, api_boot=view['api_boot'], identity=view['identity'])
    if persistent:
        discovery.persistent_startup = tuple(reports)
    record_persistent_startup(view, discovery)
    return view


class CombinedImpact(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from dcatpfi_tools import service_install
        from fault_injection.b3 import service_combined_scope as scope
        from tools.service_validation import paired_accept
        from test_projection_manifest import release

        env = environment('q4-combined')
        del env['DCAT_DEDICATED_TASK']
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.info = dict(sha256='b'*64, version='cpu')
        self.opts = dict(implementation=self.info['sha256'], version=self.info['version'],
                         manifest=release()[0], selector=None, plan='startup.2')
        self.enterContext(patch.object(service_install, 'installed_files', return_value=self.info))
        self.enterContext(patch.object(service_paired_commands, 'installed_files', return_value=self.info))
        self.enterContext(patch.object(scope, 'installed', side_effect=release))
        self.folder = self.root/'unselected'
        self.export = service_paired_commands.export
        self.public = set(paired_accept.service_public_names(model='q4'))
        self.export(self.folder, self.public)

    def test_two_protocols_one_label(self):
        from contextlib import redirect_stdout
        from io import StringIO
        out = self.root/'report.json'
        with redirect_stdout(StringIO()):
            impact.main(['combined-v1', '--export', str(self.folder), '--output', str(out),
                         '--installed', self.info['sha256'], '--version', self.info['version'],
                         '--manifest', self.opts['manifest'], '--selector', 'unset', '--plan', 'startup.2'])
        report = json.loads(out.read_bytes())
        self.assertIsNone(report['startup'])
        self.assertFalse(report['qualification_granted'] or report['calls_observed'] or report['recovery_proven'])
        full = report['declaration']
        self.assertEqual(full['branches'], {'qsa': ['qkv', 'qsa_index'], 'expert': ['experts']})
        codes, scales = full['read_only']
        self.assertEqual([codes['row'], scales['row']], [2, 21])
        self.assertEqual((codes['linear']['bits'], codes['routed']['bits']), (8, 4))
        self.assertEqual((codes['linear']['gain'], codes['routed']['gain']), (96, 6))
        self.assertEqual(scales['linear']['name'], scales['routed']['name'])
        self.assertFalse(set(full['export']['public']) & {codes['public'], scales['public']})
        for entry in full['read_only']:
            self.assertEqual(entry['state'], 'startup_read_only')
            self.assertEqual(entry['recovery'], 'RESTART_REQUIRED')
            self.assertIsNone(entry['binding'])
            for flag in ('executable', 'restart_authorized', 'calls_observed', 'counts_as_online_clean'):
                self.assertIs(entry[flag], False)
        self.assertEqual([r['command']['rows'] for r in full['entries']], [[9], [20], [11]])
        self.assertEqual([r['recovery'] for r in full['entries']],
                         ['release_private', 'restore_borrowed_codes', 'release_private'])
        single = self.root/'explicit'
        explicit = dict(self.opts, selector='q4-combined')
        with patch.dict(os.environ, DCAT_DEDICATED_TASK=explicit['selector']):
            self.export(single, self.public)
            old = impact.combined_review(single, **explicit)['declaration']
            self.assertEqual(full['export']['task'], old['export']['task'])
            self.assertEqual([entry['command']['rows'] for entry in old['entries']], [[9]])
            self.assertEqual(old['read_only'], [])
            with self.assertRaisesRegex(ValueError, 'COMBINED_SELECTOR'):
                impact.combined_review(self.folder, **self.opts)
            with self.assertRaisesRegex(ValueError, 'FIELD_CFE_IDENTITY'):
                impact.combined_review(self.folder, **explicit)
        with self.assertRaisesRegex(ValueError, 'FIELD_CFE_IDENTITY'):
            impact.combined_review(single, **self.opts)

    def test_historical_preflight_never_becomes_live_discovery(self):
        from dcatpfi_tools import service_combined
        legacy = dict(self.opts)
        del legacy['plan']
        with self.assertRaisesRegex(ValueError, 'COMBINED_REVIEW_API'):
            impact.combined_review(self.folder, **legacy)
        with patch.object(service_combined, 'persistent_startup', None):
            with self.assertRaisesRegex(ValueError, 'COMBINED_REVIEW_API'):
                impact.combined_review(self.folder, **self.opts)
            with patch.object(service_combined, 'assess_persistent', None):
                report = impact.combined_review(self.folder, **legacy)
                old, = report['declaration']['read_only']
                self.assertEqual((old['row'], old['state']), (21, 'contract_only'))
                self.assertIsNone(old['binding'])
                self.assertFalse(old['executable'])

    def test_review_requires_independent_pins_and_exact_encoding(self):
        for bad in (dict(manifest='a'*64), dict(version='old'), dict(implementation='a'*64),
                    dict(selector='q4-combined'), dict(run='c'*32)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                impact.combined_review(self.folder, **dict(self.opts, **bad))
        with patch.dict(os.environ, DCAT_DEDICATED_DP='isolated-q4-2x1'), self.assertRaises(ValueError):
            impact.combined_review(self.folder, **self.opts)
        path = self.folder/'commands.json'
        for field, value in (('gain', 1.0), ('recovery', 'RESTART_REQUIRED')):
            doc = json.loads(path.read_bytes())
            entry, = [r for r in doc['commands'] if r['rows'] == [20]]
            original = path.read_bytes()
            (entry['operation'] if field == 'gain' else entry)[field] = value
            path.write_bytes((json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode())
            with self.subTest(field=field), self.assertRaises(ValueError):
                impact.combined_review(self.folder, **self.opts)
            path.write_bytes(original)

    def test_unreviewed_target_or_merging_read_only_branches_fails(self):
        from fault_injection.b3 import service_combined_scope as scope, service_persistent_spec as spec
        from test_projection_manifest import release
        for field, value in (('format', 'W8A8_DYNAMIC'), ('layers', [0]), ('readers', ['qsa'])):
            digest, data = release()
            expert, = [item for item in data['models']['q4']['families'] if item['role'] == 'experts']
            expert[field] = value
            with self.subTest(field=field), patch.object(scope, 'installed', return_value=(digest, data)), \
                    self.assertRaisesRegex(ValueError, 'COMBINED_TARGET'):
                impact.combined_review(self.folder, **self.opts)
        with patch.object(spec, 'PERSISTENT_NAMES', (spec.SCALE_NAME,)), \
                self.assertRaisesRegex(ValueError, 'COMBINED_DISCOVERY_ROSTER'):
            impact.combined_review(self.folder, **self.opts)
        original = spec.PersistentSpec.describe
        for patch_key in ('linear', 'routed', 'recovery', 'restart_authorized'):
            def altered(item):
                claim = original(item)
                claim[patch_key] = True
                return claim
            with self.subTest(field=patch_key), patch.object(spec.PersistentSpec, 'describe', altered), \
                    self.assertRaisesRegex(ValueError, 'COMBINED_DISCOVERY_CONTRACT'):
                impact.combined_review(self.folder, **self.opts)

    def reviewer(self, view):
        from types import SimpleNamespace as NS
        from tools.service_validation import paired_q4, paired_accept
        options = NS(served_model_name=paired_q4.SERVED, host='127.0.0.1', port=19181,
                     api_server_count=1, middleware=view['dedicated_ingress']['cli'])
        cfg = NS(enforce_eager=True, enable_prefix_caching=True, enable_expert_parallel=True,
                 tensor_parallel_size=2, data_parallel_size=2, data_parallel_size_local=2,
                 pipeline_parallel_size=1, decode_context_parallel_size=1, prefill_context_parallel_size=1,
                 enable_dbo=False, speculative_config=None, max_num_seqs=32, max_num_batched_tokens=4096,
                 max_model_len=1048576, gpu_memory_utilization=0.9, async_scheduling=True,
                 additional_config=dict(enable_cpu_binding=True, multistream_overlap_shared_expert=True,
                                        enable_shared_expert_dp=True, msmonitor_use_daemon=True))
        self.enterContext(patch.object(paired_accept, 'launch', return_value=(options, cfg)))
        argv = self.root/'argv.json'
        argv.write_text(json.dumps(['vllm', *paired_q4.arguments('/model', 19181)]))
        path = self.root/'start-0'

        def review(snapshot):
            path.write_bytes(snapshot if isinstance(snapshot, bytes) else json.dumps(snapshot).encode())
            return impact.combined_review(self.folder, **self.opts, run=view['frontend']['run'],
                                          startup=path, serve_argv=argv)
        return review

    def test_persistent_identity_is_not_an_executable_site(self):
        from fault_injection.b3.service_persistent_spec import SCALE_NAME, WEIGHT_NAME
        from test_projection_manifest import release
        for path in ('fault_injection.b3.service_projection_plan.installed',
                     'fault_injection.b3.service_combined_scales.installed'):
            self.enterContext(patch(path, side_effect=release))
        for path in ('dcatpfi_tools.service_dedicated.permit', 'dcatpfi_tools.service_combined.ScalePair.session',
                     'fault_injection.b3.service_projection_snapshots.SnapshotSet.__init__'):
            self.enterContext(patch(path, side_effect=AssertionError(path)))
        view = startup_view(persistent=True)
        review = self.reviewer(view)
        checked = review(view)
        observed = checked['startup']
        section = observed['persistent_startup']
        self.assertTrue(section['recorded'])
        self.assertEqual(section['by_name'].keys(), {SCALE_NAME, WEIGHT_NAME})
        self.assertFalse(section['by_name'].keys() & observed['bindings'].keys())
        for row in checked['declaration']['read_only']:
            self.assertIsNone(row['binding'])
            result = section['by_name'][row['name']]
            self.assertEqual(result['manifest'], self.opts['manifest'])
            self.assertTrue(result['binding'])
            self.assertFalse(result['executable'] or result['restart_authorized'] or result['calls_observed'])
            self.assertEqual(result['recovery'], 'RESTART_REQUIRED')
        workers = view['persistent_startup']['workers']
        for problem in ('api_boot', 'run', 'implementation', 'manifest', 'lost', 'reordered', 'duplicate',
                        'name', 'stale', 'service', 'swapped', 'proof', 'authority'):
            broken = deepcopy(view)
            record = broken['persistent_startup']
            bundles = list(record['workers'])
            record['workers'] = bundles
            last = bundles[-1][WEIGHT_NAME]
            if problem in ('api_boot', 'run', 'implementation', 'manifest'):
                record[problem] = 'replacement'
            elif problem == 'lost':
                bundles.pop()
            elif problem == 'reordered':
                bundles.reverse()
            elif problem == 'duplicate':
                bundles[-1] = bundles[0]
            elif problem == 'name':
                del bundles[-1][WEIGHT_NAME]
            elif problem == 'stale':
                last['boot'] = workers[0][WEIGHT_NAME]['boot']
            elif problem == 'service':
                last['run'] = 'e'*32
            elif problem == 'swapped':
                bundles[-1][WEIGHT_NAME] = bundles[-1][SCALE_NAME]
            elif problem == 'proof':
                last['binding'] = '0'*64
            else:
                record['restart_authorized'] = True
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, 'PERSISTENT_STARTUP'):
                review(broken)
        # A Worker can explicitly decline one target while the other remains observable.
        missing = workers[-1][WEIGHT_NAME]
        workers[-1][WEIGHT_NAME] = dict(rank=missing['rank'], boot=missing['boot'], reason='W8_CODE_ABSENT')
        partial = review(view)['startup']['persistent_startup']['by_name']
        self.assertFalse(partial[WEIGHT_NAME].get('binding'))
        self.assertEqual(partial[WEIGHT_NAME]['missing'], [dict(rank=missing['rank'], reason='W8_CODE_ABSENT')])
        self.assertEqual(partial[SCALE_NAME], section['by_name'][SCALE_NAME])
        # These objects can be skipped by a role-specific proof. Even a null
        # permit or a duplicate subsequently overwritten by a valid value is invalid.
        valid = workers[0][WEIGHT_NAME]
        for key, target in (('section', view['persistent_startup']), ('linear', valid['qsa']),
                            ('inventory', valid['projection_inventory']),
                            ('routed', next(iter(valid['sites'].values())))):
            with self.subTest(key=key), patch.dict(target, permit=None), \
                    self.assertRaisesRegex(ValueError, 'COMBINED_STARTUP_PERMIT'):
                review(view)
        raw = json.dumps(view).encode()
        marker = b'"schema": "persistent-startup.1"'
        self.assertEqual(raw.count(marker), 1)
        with self.assertRaisesRegex(ValueError, 'SERVICE_TRIAL_DUPLICATE_FIELD'):
            review(raw.replace(marker, b'"schema": "other", ' + marker))

    def test_startup_joint_readers_require_a_producer_and_a_common_layout(self):
        from fault_injection.b3 import service_combined_scope as scope
        from test_projection_manifest import release
        layers = next(f['layers'] for f in release()[1]['models']['q4']['families'] if f['role'] == 'qkv')
        merged = layers[::2]
        view = startup_view(fused=merged, joint=True)
        review = self.reviewer(view)
        result = review(view)
        bindings = result['startup']['bindings']
        for name, proof in bindings.items():
            producer = scope.temporary_contract(name)['unit'] == 'producer'
            readers = proof['scope']['qsa']
            self.assertEqual(sorted(r['layer'] for r in readers),
                             layers if producer else sorted(set(layers) - set(merged)))
            self.assertEqual(sorted(r['layer'] for r in readers if r.get('fused')),
                             merged if producer else [])
            self.assertFalse(proof['calls_observed'] or proof['executable'])
        # Individually valid producer receipts cannot disagree about which
        # fourth slices of this same boot are usable.
        excluded = startup_view(fused=merged)
        name, = [n for n in bindings if scope.temporary_contract(n)['mode'] == 'requant']
        for worker, other in zip(view['sites'], excluded['sites'], strict=True):
            worker['sites'][name] = other['sites'][name]
        with self.assertRaisesRegex(ValueError, 'COMBINED_STARTUP_PRODUCERS'):
            review(view)

    def test_joint_and_borrowed_scopes_share_a_physical_inventory(self):
        accepted = dict(layer=7, path='q.7', widths=[8, 4])
        skipped = dict(layer=3, path='q.3', widths=[8, 4])
        partial = dict(prefix='q', fused_pairs=[accepted], excluded_pairs=[skipped])
        borrowed = dict(prefix='q', excluded_pairs=[skipped, accepted])
        layout = {}
        for unit, site in (('producer', partial), ('borrowed_input', borrowed), ('producer', partial)):
            impact._check_layout(layout, site, unit)
        # Each producer could claim a plausible different subset. They must
        # agree on the individual layers, not only the two physical columns.
        reversed_scope = dict(prefix='q', fused_pairs=[skipped], excluded_pairs=[accepted])
        with self.assertRaisesRegex(ValueError, 'COMBINED_STARTUP_PRODUCERS'):
            impact._check_layout(layout, reversed_scope, 'producer')
        with self.assertRaisesRegex(ValueError, 'COMBINED_STARTUP_BORROWED'):
            impact._check_layout(layout, partial, 'borrowed_input')
        with self.assertRaisesRegex(ValueError, 'COMBINED_STARTUP_LAYOUT'):
            impact._check_layout(layout, dict(prefix='q', excluded_pairs=[skipped]), 'borrowed_input')

    def test_startup_fusion_uses_the_declared_axis_and_all_workers(self):
        from dataclasses import replace
        from fault_injection.b3 import service_combined_scope as scope
        from test_projection_manifest import release

        _, doc = release()
        layers = next(f['layers'] for f in doc['models']['q4']['families'] if f['role'] == 'qkv')
        partial = startup_view(fused=layers[2:3])
        merged = startup_view(fused=layers)
        review = self.reviewer(partial)
        for view, omitted in ((partial, layers[2:3]), (merged, layers)):
            with self.subTest(omitted=omitted):
                result = review(view)
                self.assertEqual(tuple(result['declaration']['branches']), ('qsa', 'expert'))
                self.assertFalse(result['control_enabled'] or result['calls_observed'])
                sites = view['sites'][0]['sites']
                self.assertEqual(result['startup']['bindings'].keys(), sites.keys())
                for name, proof in result['startup']['bindings'].items():
                    self.assertFalse(proof['executable'] or proof['qualification_granted'])
                    self.assertEqual(sorted(r['layer'] for r in proof['scope']['qsa']),
                                     sorted(set(layers) - set(omitted)))
                    self.assertTrue(proof['scope']['w13'])
                    gap, = [item for item in proof['missing'] if item['role'] == 'qsa']
                    self.assertEqual((gap['layers'], gap['reason']), (omitted, 'FUSED_PAIR_READER_UNBOUND'))
                    self.assertEqual('qsa' in sites[name], omitted != layers)
        key, other, _ = merged['sites'][0]['sites']
        failures = dict(lost='DP2_API_WORKERS', stale='COMBINED_DISCOVERY',
                        wrong_ticket='COMBINED_EXPERT_WITNESS', wrong_branch='COMBINED_STARTUP_BRANCHES',
                        no_exclusion='COMBINED_STARTUP_EXCLUSIONS', partial_missing='COMBINED_STARTUP_BRANCHES',
                        reused_ticket='COMBINED_STARTUP_BRANCHES', mixed_layout='COMBINED_STARTUP_LAYOUT',
                        width='COMBINED_EXCLUSION_WIDTHS')
        for problem, expected in failures.items():
            broken = deepcopy(partial if problem in ('partial_missing', 'reused_ticket') else merged)
            records = [w['sites'][key] for w in broken['sites']]
            if problem == 'lost':
                broken['sites'].pop()
            elif problem == 'stale':
                records[-1]['boot'] = records[0]['boot']
            elif problem == 'wrong_ticket':
                a, b = records[0]['expert'], records[-1]['expert']
                a['ticket'], b['ticket'] = b['ticket'], a['ticket']
            elif problem == 'wrong_branch':
                records[0]['qsa'] = partial['sites'][0]['sites'][key]['qsa']
            elif problem == 'no_exclusion':
                del records[-1]['excluded_pairs']
            elif problem == 'partial_missing':
                for r in records:
                    del r['qsa']
            elif problem == 'reused_ticket':
                records[-1]['expert']['ticket'] = records[-1]['qsa']['ticket']
            elif problem == 'mixed_layout':
                for target, source in zip(broken['sites'], partial['sites'], strict=True):
                    target['sites'][other] = source['sites'][other]
            else:
                for r in records:
                    r['excluded_pairs'][0]['widths'][0] += 1
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, expected):
                review(broken)

        compile_plan = scope.service_plan

        def swapped(name, owners, records, *, profile):
            self.assertEqual(profile, 'q4')
            plan = compile_plan(name, owners, records, profile=profile)
            return replace(plan, targets=plan.targets[::-1])

        with patch.object(scope, 'service_plan', swapped), self.assertRaisesRegex(ValueError, 'COMBINED_STARTUP_PLAN'):
            review(merged)
        with patch.object(scope, 'service_plan', None), self.assertRaisesRegex(ValueError, 'COMBINED_STARTUP_EXCLUSIONS'):
            review(merged)

    def test_ordered_startup_refuses_mixed_generation_or_branch(self):
        from fault_injection.b3 import service_combined_scope as scope
        view = startup_view()
        review = self.reviewer(view)
        result = review(view)
        compile_plan = scope.service_plan

        def legacy(name, owners, records):
            return compile_plan(name, owners, records)

        for old in (legacy, None):
            with self.subTest(abi=old), patch.object(scope, 'service_plan', old):
                self.assertEqual(review(view), result)
        self.assertEqual(len(result['startup']['bindings']), 3)
        section = result['startup']['persistent_startup']
        self.assertFalse(section['recorded'])
        self.assertEqual(len(section['by_name']), 2)
        self.assertTrue(all(r['binding'] is None and not r['executable'] and r['reason'] == 'STARTUP_NOT_RECORDED'
                            for r in section['by_name'].values()))
        self.assertNotEqual(result['startup']['ep'], tuple(view['members']))
        self.assertFalse(result['calls_observed'] or result['control_enabled'])
        for problem in ('member', 'call', 'other_mode', 'stale', 'run', 'permit', 'boot', 'manifest'):
            broken = deepcopy(view)
            sites = broken['sites'][-1]['sites']
            key, other, _ = sites
            if problem == 'member':
                broken['sites'].pop()
            elif problem == 'call':
                del sites[key]
            elif problem == 'other_mode':
                sites[key]['expert'] = sites[other]['expert']
            elif problem == 'stale':
                sites[key]['boot'] = 'replacement'
            elif problem == 'run':
                broken['identity'][0]['replica']['run'] = 'e'*32
            elif problem == 'permit':
                sites[key]['permit'] = 'unexpected'
            elif problem == 'boot':
                broken['status'][0]['boot'] = 'replacement'
            else:
                sites[key]['qsa']['dispatch']['manifest'] = 'd'*64
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                review(broken)
