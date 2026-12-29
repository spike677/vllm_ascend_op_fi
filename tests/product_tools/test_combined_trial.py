"""CPU acceptance-tool checks, without a Worker, service, permission or NPU."""
from copy import deepcopy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory

import test_combined_scope as fixture
from test_saturation_expert_review import reports
from dcatpfi_tools import service_dedicated_worker as worker
from dcatpfi_tools.service_combined import compact
from tools.service_validation import build_dedicated, combined_review, combined_trial as trial
from tools.service_validation import visual_cases as cases


NAME = 'b3.row9.quant_saturation'
PROFILE = dict(model='q4', operation='dedicated-visual', protocol='q4-combined',
               api_count=1, exercise=cases.SATURATION_SOAK)
KEY = ['cpu', 'probe', 2, NAME]


def read_trial(profile):
    root = Path(build_dedicated.__file__).parent
    original = Path.read_bytes

    def read(self):
        if self == Path('/trial/profile.json'):
            return json.dumps(profile).encode()
        return original(self)

    with patch.object(sys, 'path', [str(root), *sys.path]), patch.object(Path, 'read_bytes', read):
        return runpy.run_path(str(root/'dedicated_trial.py'))


class CombinedTrial(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, DCAT_SERVICE_PROFILE='q4',
                                     DCAT_DEDICATED_DP='isolated-q4-2x1', DCAT_DEDICATED_TASK='q4-combined'))

    def test_guard_latches_before_launch_and_during_health(self):
        for phase in ('before', 'starting', 'waiting', 'ready'):
            with self.subTest(phase=phase), TemporaryDirectory() as tmp:
                state=read_trial(PROFILE)['run'].__globals__
                root=Path(tmp)
                hold=root/'window-hold'
                child=Mock(returncode=0)
                child.poll.return_value=None
                spawn=Mock(return_value=child)
                def pause(when):
                    if phase==when:
                        hold.touch()
                def health(*args, **kwargs):
                    pause('ready')
                    response=Mock(status=200)
                    return nullcontext(response)
                pause('before')
                if phase=='ready':
                    (root/'socket').touch()
                    (root/'open').write_text('{}')
                with patch.dict(state, OUT=root, ROOT=root, SOCKET=root/'socket',
                                sp=Mock(Popen=spawn), idle=Mock(), authorize=Mock(),
                                time=Mock(monotonic=lambda:0,sleep=lambda _:pause('waiting')),
                                save=lambda label,obj:pause(label)), patch('urllib.request.urlopen',health):
                    with self.assertRaisesRegex(Exception,'WINDOW_HOLD'):
                        state['run']()
                    state['idle'].assert_not_called()
                    state['authorize'].assert_not_called()
                    launched=int(phase in ('waiting','ready'))
                    self.assertEqual(spawn.call_count,launched)
                    self.assertEqual(child.terminate.call_count,launched)
                    with self.assertRaisesRegex(Exception,'WINDOW_HOLD'):
                        state['infer']('warmup',[6])
                    with self.assertRaisesRegex(Exception,'WINDOW_HOLD'):
                        state['exercise'](NAME,False)

    def test_profile_and_argv(self):
        entry = read_trial(PROFILE)
        self.assertEqual(entry['EXERCISES'], list(worker.scope()))
        self.assertEqual(entry['PUBLIC'], {NAME: 'quant.saturation'})
        self.assertEqual(entry['FILTER'], {})
        args = entry['COMMAND']
        self.assertEqual(args[:2], ['vllm', 'serve'])
        for name, value in (('api-server-count', '1'), ('tensor-parallel-size', '1'),
                            ('data-parallel-size', '2'), ('data-parallel-size-local', '2')):
            self.assertEqual(args[args.index('--'+name)+1], value)
        self.assertIn('--enable-expert-parallel', args)
        self.assertFalse(entry['paired_control']())
        # Stop at the actual open argv. No simulated success or subprocess.
        for registry in (False, True):
            calls = []
            def command(label, argv):
                calls.append(argv)
                if label.endswith('-open'):
                    raise ValueError('STOP_AT_OPEN')
            exercise = entry['exercise']
            with patch.dict(exercise.__globals__, command=command, infer=lambda *a, **k: []):
                with self.assertRaisesRegex(ValueError, 'STOP_AT_OPEN'):
                    exercise(NAME, registry)
            self.assertEqual(calls[-1], ['dcatpfi-registry', 'enable', entry['section']('quant.saturation')]
                             if registry else ['dcat', 'inject', 'quant.saturation'])

    def test_profile_rejection(self):
        for changes in (dict(api_count=2), dict(exercise=cases.STACK_SHARED), dict(weight_layers='3')):
            with self.assertRaises(ValueError):
                read_trial(dict(PROFILE, **changes))
        with patch.dict(os.environ, DCAT_DEDICATED_TASK='q4-ep-stack'), self.assertRaises(ValueError):
            read_trial(PROFILE)
        for options in (dict(saturation_soak=False), dict(api_count=2), dict(ep_stack=True),
                        dict(dp_queries=True), dict(quant_sample=True), dict(dp_weight_layers='3')):
            with self.assertRaises(ValueError):
                build_dedicated.stage(None, None, **dict(dict(combined=True, api_count=1,
                                                               saturation_soak=True), **options))

    def test_visual_and_unarmed_control_never_use_combined_default(self):
        source = (Path(build_dedicated.__file__).parent/'dedicated_entry.sh').read_text(encoding='utf-8')
        self.assertIn('export DCAT_DEDICATED_TASK=visual', source)
        for paired in (False, True):
            profile = dict(model='q4', operation='dedicated-visual')
            if paired:
                profile['protocol'] = 'paired-control'
            with patch.dict(os.environ, DCAT_DEDICATED_TASK='visual'):
                entry = read_trial(profile)
                with patch.object(Path, 'read_bytes', return_value=json.dumps(profile).encode()):
                    self.assertEqual(entry['paired_control'](), paired)
                    self.assertFalse(worker.combined())
                    self.assertNotIn(NAME, entry['ORDER'])
                    del os.environ['DCAT_DEDICATED_TASK']
                    with self.assertRaisesRegex(ValueError, 'VISUAL_TASK'):
                        entry['paired_control']()

    def test_require_complete_pregrant_evidence(self):
        case = fixture.Combined()
        self.addCleanup(case.doCleanups)
        case.build(column=False)
        records = [dict(r, site=worker.COMBINED_SITE, witness=r['binding'],
                        reason='ValueError SERVICE_READ_ONLY') for r in case.rows]
        def select(rows):
            return trial.selection(rows, case.owners, case.ids, case.name)
        result = select(records)
        self.assertEqual(result['missing'][0]['reason'], 'FUSED_SOURCE_UNEXPOSED')
        self.assertFalse(result['qualification_granted'] or result['executable'])
        for other in (records[:-1], records[::-1], [dict(records[0], permit='other'), records[1]],
                      [records[0], dict(records[1], witness=records[1]['qsa']['witness'])]):
            with self.assertRaises(ValueError):
                select(other)

    def test_compact_same_rank_same_generation(self):
        def evidence(extra):
            samples, cfg = reports(3, empty=extra)
            rows = []
            for rank, report in zip(cfg['owners'].members, samples, strict=True):
                raw = dict(report, pending_join=True)
                totals = {k: raw.pop(k) for k in ('active_pairs', 'per_engine', 'remote_to_idle')}
                rows.append(dict(rank=rank, boot=str(rank), key=KEY, operation='on',
                                 branches=dict(expert=raw), expert_totals=totals))
            return rows
        ready, final = evidence(0), evidence(1)
        def row(i, item):
            return dict(rank=item['rank'], boot=item['boot'], engine=i, ok=True)
        draft = dict(prepared_workers=[dict(row(i,x), run=KEY[0], binding=KEY, report=x)
                                       for i,x in enumerate(ready)],
                     applied=[dict(row(i,x), service=KEY[0], owner=KEY[1], generation=KEY[2],
                                   name=KEY[3], binding=None, final=x) for i,x in enumerate(final)])
        packed = compact(draft, None)
        middle = [v['report'] for v in packed['prepared_workers']]
        self.assertEqual(combined_review.restore_prefix(middle, final), ready)
        with self.assertRaises(ValueError):
            combined_review.restore_prefix(middle[::-1], final)
        middle[0]['branches']['expert']['frames'][0]['sha256'] = '0'*64
        with self.assertRaises(ValueError):
            combined_review.restore_prefix(middle, final)

    def test_remote_only_and_fused_w2_gap(self):
        e, cfg = reports(3)
        members, rows = [], []
        for rank, expert in zip(cfg['owners'].members, e, strict=True):
            n = expert['stream'][0]['local_tokens']
            a = dict(first_failure=None, open_step=False, rejected=0, recovery_required=False,
                     attempts=dict(failed=0,hits=n), readers=2*n, events=dict(steps=n),
                     replica_axis=dict(steps=[dict(counts=[1])]*n,omitted=0),
                     valid_rows=dict(q=n,k=n) if n else {})
            members.append(dict(rank=rank, qsa_changed_reads=n, qsa_reads=2*n,
                                expert_changed_calls=expert['attempts']['hits'], expert_reads=expert['readers']))
            branches = dict(qsa=a, expert=dict(expert, pending_join=True))
            rows.append(dict(rank=rank, value=dict(report=dict(branches=branches))))
        reply = dict(ranks=rows, combined=dict(key=KEY, operation='on', effective_tokens=3,
                                              qualification_granted=False, members=members))
        opened = dict(active_key=dict(key=KEY), evidence=dict(operation='on'))
        wave = trial.wave(reply, opened)
        self.assertEqual(wave['qsa']['hits'], [0,3])
        self.assertEqual(wave['expert']['hits'], [6,6])
        self.assertEqual(wave['expert']['progress'][0]['local_valid'], 0)
        for change in (dict(effective_tokens=6), dict(operation='stale'), dict(members=members[::-1])):
            with self.assertRaises(ValueError):
                trial.wave(dict(reply,combined=dict(reply['combined'],**change)),opened)
        damaged = deepcopy(reply)
        damaged['combined']['members'][0]['expert_reads'] -= 1
        with self.assertRaises(ValueError):
            trial.wave(damaged, opened)

    def test_completion_needs_both_recoveries_and_late_reads(self):
        members = [dict(rank=0, remote_to_idle=1), dict(rank=1, remote_to_idle=0)]
        summary = dict(members=members, missing=[dict(role='w2', reason='FUSED_SOURCE_UNEXPOSED')])
        prep, clean, ranks = [], [], []
        for rank in (0,1):
            held = {b:dict(unmodified=[rank,b]) for b in trial.BRANCHES}
            verified = {b:dict(operands=[rank,b], idle_audit=True, restored=True, bytes_verified=True,
                               hooks=0, leases=0, owners=0, bindings=0) for b in trial.BRANCHES}
            prep.append(dict(rank=rank,boot=str(rank),branches=held))
            clean.append(dict(rank=rank,boot=str(rank),branches=verified))
            a = dict(events=dict(steps=5),replica_axis=dict(steps=[dict(counts=[1])]*5,omitted=0),
                     valid_rows=dict(q=5,k=5))
            track = dict(completed=5, tokens=10, local_tokens=5, physical_rows=10,
                         peak_valid=2, retained=5, schedule='one', max_batched_tokens=8192)
            e = dict(stream=[track], paths=['layer.0'], records=[{}]*5, completed_steps=5, steps=5)
            ranks.append(dict(value=dict(report=dict(branches=dict(qsa=a,expert=e)))))
        opened = dict(active_key=dict(key=KEY),evidence=dict(drained=prep))
        closed = dict(recovery_proven=True,evidence=dict(applied=clean,combined=summary))
        last = dict(combined=summary,ranks=ranks)
        waves = [{b:dict(hits=[i,i], readers=[2*i,2*i], progress=cases.saturation_progress(
                          trial.branch_reports(last,b),expert=b=='expert')) for b in trial.BRANCHES}
                 for i in range(1,6)]
        for i, w in enumerate(waves,1):
            for sample in w.values():
                for step in sample['progress']:
                    step.update(steps=i,retained=i,local_valid=i)
        result, _ = trial.finish(opened, closed, last, waves, registry=True)
        self.assertTrue(result['partial_scope'] and result['audit'])
        self.assertFalse(result['qualification_granted'])
        for branch in trial.BRANCHES:
            damaged = deepcopy(closed)
            damaged['evidence']['applied'][1]['branches'][branch]['operands'][0] = 0
            with self.assertRaisesRegex(ValueError, 'COMBINED_RESTORE'):
                trial.finish(opened, damaged, last, waves, registry=True)
            stale = deepcopy(waves)
            stale[-1][branch]['hits'] = stale[-2][branch]['hits']
            with self.assertRaisesRegex(ValueError, 'NO_LATE_CONSUMPTION'):
                trial.finish(opened, closed, last, stale, registry=True)
