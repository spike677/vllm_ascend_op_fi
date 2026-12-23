"""Replay the real paired layer packets. No service, grant file or NPU is used."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_combined as product, service_control
from fault_injection.b3.service_snapshot_ownership import Owners
from dcatpfi_tools import service_paired_commands
from tools.service_validation import paired_accept, paired_commands, paired_images, paired_routes, paired_text_io
from tools.service_validation import paired_combined as audit
import test_combined_control as fixture
import test_paired_commands as cli


def json_copy(value):
    return json.loads(json.dumps(value))


def setup_default():
    env = cli.environment('q4-combined')
    del env['DCAT_DEDICATED_TASK']
    return patch.dict(os.environ, env, clear=True)


def grant_bytes(statement):
    return dict(statement, sha256=sha256(json.dumps(statement, sort_keys=True).encode()).hexdigest())


def facts(name, fused=(), *, joint=False, steps=1):
    """Collect non-contiguous, non-numeric member order from both physical producers."""
    receipt = product.Pair.receipt
    base=fixture.local_session.NAME if product.CONTRACTS[name].mode=='previous_scale' else name
    with patch.object(fixture, 'NAME', name), patch.object(fixture.local_session, 'NAME', base), \
            patch.object(product.Pair, 'receipt', lambda self, selected=None: receipt(self, selected or name)):
        items = [fixture.receipts(engine, local, fused=fused, joint=joint,steps=steps)
                 for engine in range(2) for local in range(2)]
    ids = [item.identity for item in items]
    run = ids[0]['replica']['run']
    census = dict(api_count=1, apis=[0], phase='startup', lb='internal', width=2,
                  run=run, tp={x['replica']['engine']:x['tp'] for x in ids},
                  ep=ids[0]['replica']['ep'], boots={x['rank']:x['boot'] for x in ids})
    owners = Owners.bind(census, ids)
    records = [dict(rank=x.identity['rank'], boot=x.identity['boot'], ok=True,
                    sites={name:dict(x.site, site=product.site(name), witness=x.site['binding'],
                                     reason='ValueError SERVICE_READ_ONLY')}) for x in items]
    view = dict(frontend=dict(run=run), members=list(owners.members), identity=ids, sites=records)
    statement = dict(scope='isolated-development', expires=1,
                     boots=dict(zip(map(str, owners.members), owners.boots, strict=True)),
                     targets={name:{str(x.identity['rank']):x.site['binding'] for x in items}})
    grant = grant_bytes(statement)
    row, = [r for r in cli.bound(None) if r['internal'] == name]
    case = paired_images.bind(view, census, owners, row, grant)
    active = dict(name=name, owner=fixture.OWNER, key=items[0].key)
    ctrl = NS(identity=ids, owners=owners, members=owners.members, active_discovery=case.sites,
              _active_plan=case.plan,
              held=[dict(item.prepare, rank=x['rank'], boot=x['boot'], operation=fixture.ON)
                    for item, x in zip(items, ids, strict=True)],
              current=active, grouped=True, combined=True)
    rows = json_copy([item.read for item in items])
    summary = product.reconcile(ctrl, rows)
    def identity(x):
        return dict(rank=x['rank'], boot=x['boot'], engine=x['replica']['engine'], ok=True)
    stop = dict(prepared_workers=[dict(identity(x), report=r, binding=active['key'], run=run)
                                 for x, r in zip(ids, rows, strict=True)],
                applied=[dict(identity(x), **json_copy(item.clean), binding=None, service=run,
                              owner=active['owner'], generation=active['key'][2], name=name)
                         for x, item in zip(ids, items, strict=True)])
    stop['combined'] = product.finish(ctrl, stop['applied'])
    return NS(controller=ctrl, case=case, census=census, statement=statement, rows=json_copy(rows),
              summary=json_copy(summary), clean=json_copy(stop))


class CombinedAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(setup_default())
        cls.enterClassContext(patch.object(fixture.scope, 'installed', side_effect=fixture.release))
        cls.enterClassContext(patch('fault_injection.b3.service_projection_plan.installed',
                                    side_effect=fixture.release))
        cls.example = facts(product.saturation())

    def test_collect_uses_effective_scope_but_rechecks_raw_environment(self):
        f = self.example
        run = f.controller.owners.service
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(paired_text_io.worker, 'environment', return_value=root))
        self.enterContext(patch.object(paired_text_io.service_socket, 'address', return_value=root))
        self.enterContext(patch.object(paired_text_io, 'installed_files', return_value=dict(sha256='test')))
        self.enterContext(patch.object(paired_text_io, 'check_registrations'))
        self.enterContext(patch.object(paired_text_io, 'read_record',
                          side_effect=lambda p: f.case.view if p.name == 'start-0' else dict(run=run)))
        self.enterContext(patch.object(paired_text_io.paired_q4, 'startup',
                                       return_value=dict(f.census, port=9081)))
        for program in ('dcat', 'dcatpfi-registry'):
            io = paired_text_io._Local(run=run, installed='test', expected={}, variant=product.saturation(),
                                       public=f.case.row['public'], program=program)
            self.assertTrue(io.imaged and not io.expert)
            self.assertEqual(io.task, 'q4-combined')
            self.assertIsNone(io.requested_task)
            with patch.dict(os.environ, DCAT_DEDICATED_TASK=io.task), self.assertRaisesRegex(ValueError, 'PAIRED_GATE'):
                io._check()

    def test_unset_task_names_literal_actions_and_unambiguous_old_task(self):
        info = dict(sha256='b'*64, version='cpu')
        with TemporaryDirectory() as temp, patch.object(service_paired_commands, 'installed_files', return_value=info):
            for task in (None,'q4-combined'):
                override = {} if task is None else dict(DCAT_DEDICATED_TASK=task)
                with patch.dict(os.environ, override):
                    folder = Path(temp)/str(task)
                    planned = cli.bound(task)
                    service_paired_commands.export(folder, {x['public'] for x in planned})
                    records, result = paired_accept.selected(folder, info['sha256'], info['version'])
                    self.assertEqual(records, planned)
                    self.assertEqual(result['task'], 'q4-combined')
                    self.assertEqual(set(r['internal'] for r in records), set(product.names()))
                    self.assertFalse(result['field_elf_proven'] or result['qualification_granted'])
                    actions = paired_commands.actions((folder/'paired.cfe').read_bytes(), records)
                    for r in records:
                        self.assertEqual(actions[r['public']], r['registry'])
                        self.assertEqual(r['dcat']['enable'], ['dcat','inject',r['public']])
                        self.assertIsNone(paired_images.selection(r))
            with self.assertRaisesRegex(ValueError, 'FIELD_CFE_IDENTITY'):
                paired_accept.selected(folder, info['sha256'], info['version'])

    def test_fusion_uses_the_granted_extent(self):
        _,doc=fixture.release()
        layers=next(f['layers'] for f in doc['models']['q4']['families'] if f['role']=='qkv')
        for name in product.names():
            for excluded in (layers[2:3],layers):
                with self.subTest(name=name,omitted=len(excluded)):
                    f=facts(name,excluded)
                    ctrl=f.controller
                    f.case.verify_prepared(ctrl.held,ctrl.owners)
                    wave=audit.wave(ctrl,f.rows,f.summary,None,2)
                    self.assertEqual(wave['requests_by_engine'],[2,0])
                    self.assertEqual(sum(m['qsa_reads'] for m in wave['members']),4*(len(layers)-len(excluded)))
                    self.assertEqual(f.summary['missing'][0]['layers'],excluded)
                    self.assertTrue(all(m['remote_to_idle'] for m in wave['members'][2:]))
                    self.assertEqual(audit.restored(ctrl,f.rows,product.compact(f.clean,ctrl.members)),
                                     audit.restored(ctrl,f.rows,f.clean))
                    self.check_listing(f)
                    wrong=deepcopy(f.rows)
                    wrong[-1]['branches']['qsa']={}
                    with self.assertRaises((ValueError,KeyError)):
                        audit.replay_status(ctrl,wrong,f.summary)

    def test_granted_joint_paths_through_status_and_clean(self):
        axis = next(f['layers'] for f in fixture.release()[1]['models']['q4']['families']
                    if f['role'] == 'qkv')
        for mode, merged in (('saturation', axis[::2]), ('requant', axis)):
            name, = [n for n in product.names() if fixture.scope.temporary_contract(n)['mode'] == mode]
            with self.subTest(name=name):
                f = facts(name, merged, joint=True)
                ctrl = f.controller
                f.case.verify_prepared(ctrl.held, ctrl.owners)
                wave = audit.wave(ctrl, f.rows, f.summary, None, 2)
                self.assertEqual(wave['requests_by_engine'], [2, 0])
                self.assertEqual(sum(m['qsa_reads'] for m in wave['members']), 2*(2*len(axis)-len(merged)))
                for rank, report, sample in zip(ctrl.members, f.rows, wave['qsa'], strict=True):
                    declared = ctrl.active_discovery[str(rank)]['fused_pairs']
                    self.assertEqual([r['layer'] for r in declared], merged)
                    qsa = report['branches']['qsa']
                    self.assertEqual(qsa['joint_reads'], {r['path']: qsa['steps'] for r in declared})
                    self.assertEqual(sample['joint_reads'], qsa['joint_reads'])
                self.assertEqual(audit.restored(ctrl, f.rows, product.compact(f.clean, ctrl.members)),
                                 audit.restored(ctrl, f.rows, f.clean))
                self.check_listing(f)
                if mode == 'saturation':
                    self.check_joint_readback(f)
                failed = deepcopy(f.clean)
                failed['applied'][-1]['final']['branches']['qsa']['joint_reads'].clear()
                with self.assertRaisesRegex(ValueError, 'JOINT_READS'):
                    audit.restored(ctrl, f.rows, failed)

    def check_joint_readback(self, f):
        """Even identical before/after operands must belong to this boot's physical plan."""
        ctrl = f.controller
        qsa = [r['branches']['qsa'] for r in ctrl.held]
        if all('scope' not in b and 'layout' not in b['unmodified'] for b in qsa):
            return  # Legacy receipts only support the original copy comparison.
        split = self.example.controller
        self.assertEqual(ctrl.members, split.members)
        for rank, branch in zip(ctrl.members, qsa, strict=True):
            self.assertEqual(branch['scope'], ctrl.active_discovery[str(rank)]['qsa']['ticket'])
            self.assertIn('layout', branch['unmodified'])
        self.assertNotEqual(qsa[0]['unmodified']['layout'],
                            split.held[0]['branches']['qsa']['unmodified']['layout'])
        for problem in ('other_member_scope', 'one_byte', 'split_readback'):
            held, applied = deepcopy(ctrl.held), deepcopy(f.clean['applied'])
            if problem == 'other_member_scope':
                held[-1]['branches']['qsa']['scope'] = qsa[0]['scope']
            else:
                for ready, closed, source in zip(held, applied, split.held, strict=True):
                    branch = ready['branches']['qsa']
                    if problem == 'one_byte':
                        branch['unmodified'].update(count=1, bytes=1)
                    else:
                        # Keep the original rank, boot and ticket. Only the physical layout differs.
                        branch['unmodified'] = deepcopy(source['branches']['qsa']['unmodified'])
                    closed['branches']['qsa']['operands'] = deepcopy(branch['unmodified'])
            with self.subTest(problem=problem, phase='drained'), self.assertRaises(ValueError):
                f.case.verify_prepared(held, ctrl.owners)
            with self.subTest(problem=problem, phase='clean'), self.assertRaises(ValueError):
                product.finish(NS(**dict(vars(ctrl), held=held)), applied)

    def test_mixed_fusion_respects_the_declared_axis_and_every_member(self):
        name = product.saturation()
        source = self.example.case.view['sites']
        records = [deepcopy(r['sites'][name]) for r in source]
        axis = next(f['layers'] for f in fixture.release()[1]['models']['q4']['families']
                    if f['role'] == 'qkv')
        first, last = axis[0], axis[-1]
        for site in records:
            dispatch = site['qsa']['dispatch']
            readers = {r['layer']: r for r in dispatch['readers']}
            for key, layer in (('fused_pairs', last), ('excluded_pairs', first)):
                pair = dict(layer=layer, path=readers[layer]['qkv'], widths=[8, 4])
                site[key], dispatch[key] = [pair], [deepcopy(pair)]
            readers.pop(first)
            readers[last].update(index=readers[last]['qkv'], hot=True, share_eligible=False, fused=True)
            dispatch['readers'] = list(readers.values())
        for mode in ('saturation', 'requant'):
            self.assertEqual(audit.projection_axis(records, axis, mode), axis[1:])
        with self.assertRaisesRegex(ValueError, 'PAIRED_FUSED_MODE'):
            audit.projection_axis(records, axis, 'previous')
        for error in ('empty', 'duplicate', 'overlap', 'unknown', 'peer', 'dispatch', 'reader', 'omission'):
            bad = deepcopy(records)
            for site in bad:
                d = site['qsa']['dispatch']
                if error == 'empty':
                    d['fused_pairs'] = site['fused_pairs'] = []
                elif error == 'duplicate':
                    site['fused_pairs'] *= 2
                elif error == 'overlap':
                    site['fused_pairs'] = site['excluded_pairs']
                elif error == 'unknown':
                    site['fused_pairs'][0]['layer'] = max(axis) + 1
            if error == 'peer':
                del bad[-1]['fused_pairs']
            elif error == 'dispatch':
                del d['fused_pairs']
            elif error == 'reader':
                next(r for r in d['readers'] if r['layer'] == last)['index'] = 'another.owner'
            elif error == 'omission':
                d['readers'].pop()
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, 'PAIRED_FUSED'):
                audit.projection_axis(bad, axis, 'saturation')

    def test_joint_reader_is_local_once_per_physical_step(self):
        site = dict(fused_pairs=[dict(layer=i, path=p, widths=[8, 4])
                                 for i, p in ((3, 'main'), (7, 'other'))])
        calls = dict(main=5, other=5)
        branch = dict(steps=5, joint_reads=calls, physical_reads=calls,
                      reader_routes={p: {'local/1':dict(calls=2), 'local/258+':dict(calls=3)}
                                     for p in calls})
        audit.joint_reads(site, dict(qsa=branch))
        audit.joint_reads(site, dict(qsa=dict(steps=0, joint_reads=dict(main=0, other=0),
                                               physical_reads={}, reader_routes={})))
        for change in (dict(joint_reads={}), dict(joint_reads=dict(main=5, other=5.0)),
                       dict(joint_reads=dict(main=10)), dict(physical_reads=dict(main=5, other=10)),
                       dict(reader_routes=dict(branch['reader_routes'], main={'shared/1':dict(calls=5)}))):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'PAIRED_JOINT'):
                audit.joint_reads(site, dict(qsa=dict(branch, **change)))
        with self.assertRaisesRegex(ValueError, 'PAIRED_UNPLANNED_JOINT'):
            audit.joint_reads({}, dict(qsa=dict(joint_reads={})))

    def test_four_owners_two_business_requests_and_remote_receivers(self):
        for name in product.names():
            with self.subTest(name=name):
                f = self.example if name == product.saturation() else facts(name)
                ctrl = f.controller
                f.case.verify_prepared(ctrl.held, ctrl.owners)
                sample = audit.wave(ctrl, f.rows, f.summary, None, 2)
                self.assertEqual(sample['tokens'], 3)
                self.assertEqual(sample['requests_by_engine'], [2,0])
                self.assertEqual([r['rank'] for r in sample['members']], list(ctrl.owners.members))
                for item in sample['members'][2:]:
                    self.assertEqual(item['qsa_reads'], 0)
                    self.assertGreater(item['remote_to_idle'], 0)
                self.assertFalse(f.summary['qualification_granted'])
                self.assertEqual(f.summary['missing'], f.case.readers['missing'])
                clean = product.compact(f.clean, ctrl.members)
                self.assertEqual(audit.restored(ctrl, f.rows, clean), audit.restored(ctrl, f.rows, f.clean))
                self.check_listing(f)

    def test_combined_expert_prefix_and_qsa_full_detail(self):
        from fault_injection.b3 import service_expert_join as join
        with patch.object(join,'SAMPLE_STEPS',1):
            f=facts(product.saturation(),steps=2)
            sample=audit.wave(f.controller,f.rows,f.summary,None,2)
            self.assertEqual(sample['completed_steps'],2)
            self.assertEqual(sample['retained_by_member'],[1]*4)
            self.assertFalse(sample['full_replay'])
            self.assertTrue(sample['schedule_complete'])
            self.assertEqual((sample['tokens'],sample['requests_by_engine']),(6,[2,0]))
            self.assertTrue(all(m['remote_to_idle'] for m in sample['members'][2:]))
            audit.restored(f.controller,f.rows,f.clean)
            bad=deepcopy(f.clean)
            bad['applied'][0]['final']['branches']['expert']['stream'][0]['hits']+=1
            with self.assertRaises(ValueError):
                audit.restored(f.controller,f.rows,bad)

    def check_listing(self, f):
        ctrl, case = f.controller, f.case
        name = case.row['internal']
        selected = dict(readers=case.readers, site=product.site(name))
        ranks = [dict(rank=x['rank'], ok=True, value=dict(owner=fixture.OWNER, report=rep,
                      recipe=service_control.site_recipe(ctrl, name, x, selected)))
                 for x, rep in zip(ctrl.identity, f.rows, strict=True)]
        result = json_copy(dict(exit_code=0, active_key=ctrl.current, inflight=0, identity=ctrl.identity,
                           service=ctrl.owners.service, public_name=case.row['public'], ranks=ranks,
                           command=dict(verb='query'), qualification_granted=False))
        case.listing(result, 'query', ctrl.current)
        paired_routes.check_active(result, case.view, ctrl.current, combined=True, plan=case.plan)
        if not case.readers['qsa']:
            from tools.service_validation import paired_q4
            label,_=case.commands('dcat')
            docs={label+'-open':dict(active_key=ctrl.current),label+'-before-clean':result,
                  label+'-before':{},label+'-after-base':{}}
            with patch.object(paired_q4,'audit'), patch.object(paired_routes,'check_requests'), \
                    patch.object(paired_images.Binding,'verify_commands'):
                case.replay(docs.__getitem__,'dcat',{},ctrl.owners)
            args=dict(variant=name,public=case.row['public'],program='dcat',owners=ctrl.owners)
            with self.assertRaisesRegex(ValueError,'COMBINED_BINDING_REQUIRED'):
                paired_q4.cycle(None,[case.view],case.grant,**args)
            class ReachedCycle(Exception):
                pass
            with patch.object(audit,'cycle',side_effect=ReachedCycle), self.assertRaises(ReachedCycle):
                paired_q4.cycle(None,[case.view],case.grant,combined=case,**args)
        failed = deepcopy(result)
        last = failed['ranks'][-1]
        last['value']['report']['branches']['expert']['rejected'] = 1
        with self.assertRaisesRegex(ValueError, 'COMBINED_FAILED'):
            audit.active_report(last['value']['report'], ctrl.current, last['rank'],plan=case.plan)
        paired_routes.check_active(failed, case.view, ctrl.current, combined=True,plan=case.plan)
        result['ranks'][-1]['value']['recipe']['reader_bindings']['expert'] = {}
        with self.assertRaisesRegex(ValueError, 'COMBINED_READERS'):
            case.listing(result, 'query', ctrl.current)
        result['ranks'][-1]['value']['report']['branches']['expert']['open_step'] = True
        with self.assertRaisesRegex(ValueError, 'COMBINED_UNRESOLVED'):
            paired_routes.check_active(result, case.view, ctrl.current, combined=True,plan=case.plan)

    def test_failed_union_never_falls_back_to_a_local_task(self):
        f, name = self.example, product.saturation()
        case, owners = f.case, f.controller.owners
        def bind(view=case.view, row=case.row, statement=f.statement):
            return paired_images.bind(view, f.census, owners, row, grant_bytes(statement))
        for key, value in [('target_filter',dict(module_glob='*')), ('recovery','RESTART_REQUIRED')]:
            with self.assertRaisesRegex(ValueError, 'IMAGE_FILTER'):
                bind(row=dict(case.row, **{key:value}))
        statement = deepcopy(f.statement)
        rank = str(owners.members[-1])
        statement['targets'][name][rank] = case.sites[rank]['expert']['ticket']
        with self.assertRaisesRegex(ValueError, 'COMBINED_TARGET'):
            bind(statement=statement)
        for bad in (case.view['sites'][:-1], case.view['sites'][::-1]):
            with self.assertRaises(ValueError):
                bind(view=dict(case.view, sites=bad))
        view = deepcopy(case.view)
        del view['sites'][-1]['sites'][name]['expert']
        with self.assertRaisesRegex(ValueError, 'COMBINED_BINDING'):
            bind(view=view)

    def test_evidence_gaps_and_stale_frames(self):
        f = self.example
        def verify(rows):
            return audit.wave(f.controller, rows, f.summary, None, 2)
        with self.assertRaisesRegex(ValueError, 'COMBINED_REPORTS'):
            verify(f.rows[:-1])
        for key, change, expected in (
                ('expert_totals',dict(remote_to_idle=0),'COMBINED_COUNTERS'),
                ('branches',dict(expert=dict(f.rows[-1]['branches']['expert'], records=[])), 'EP_DETAIL_MISSING')):
            rows = deepcopy(f.rows)
            rows[-1][key].update(change)
            with self.assertRaisesRegex(ValueError, expected):
                verify(rows)
        rows = deepcopy(f.rows)
        rows[-1]['key'][2] += 1
        with self.assertRaisesRegex(ValueError, 'COMBINED_STATUS_MEMBER'):
            verify(rows)
        for field, expected in (('requests','AXIS_DETAIL_MISSING'),('slots','COMBINED_LOCAL_AXIS')):
            rows = deepcopy(f.rows)
            step = rows[0]['branches']['qsa']['replica_axis']['steps'][0]
            if field == 'slots':
                step[field].reverse()
            else:
                del step[field]
            with self.assertRaisesRegex(ValueError, expected):
                verify(rows)

    def test_plan_pinned_before_the_worker_vote(self):
        f = self.example
        case, ctrl = f.case, f.controller
        if case.plan is None:
            self.assertFalse(hasattr(product, 'service_plan'))
            case.verify_prepared(ctrl.held, ctrl.owners)
            return
        self.assertEqual(case.plan.roles, ('qsa', 'expert'))
        self.assertEqual(case.plan.members, tuple(zip(ctrl.members, ctrl.owners.boots, strict=True)))
        bad = replace(case.plan, targets=case.plan.targets[::-1])
        with self.assertRaisesRegex(ValueError, 'COMBINED_PLAN_DRIFT'):
            replace(case, plan=bad).verify_prepared(ctrl.held, ctrl.owners)
        with patch.object(ctrl, '_active_plan', bad):
            with self.assertRaisesRegex(ValueError, 'COMBINED_PLAN_DRIFT'):
                audit.replay_status(ctrl, f.rows, f.summary)
            with self.assertRaisesRegex(ValueError, 'COMBINED_PLAN_DRIFT'):
                audit.restored(ctrl, f.rows, f.clean)
        with self.assertRaisesRegex(ValueError, 'PAIRED_COMBINED_PLAN_API'):
            replace(case, plan=None).verify_prepared(ctrl.held, ctrl.owners)

    def test_clean_requires_both_branches_each_rank_and_same_prefix(self):
        f = self.example
        for branch in ('qsa', 'expert'):
            bad = deepcopy(f.clean)
            bad['applied'][-1]['branches'][branch]['bytes_verified'] = False
            with self.assertRaises(ValueError):
                audit.restored(f.controller, f.rows, bad)
        compact = deepcopy(product.compact(f.clean, f.controller.members))
        compact['prepared_workers'][-1]['report']['branches']['expert']['frames'][0]['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'EP_CLEAN_LAYER'):
            audit.restored(f.controller, f.rows, compact)
