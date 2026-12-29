"""Short installed-default probes. CPU fixtures confer no device authorization."""
from copy import deepcopy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import test_combined_scope as fixture
import test_composite_previous as previous
from test_combined_trial import PROFILE, read_trial
from test_saturation_expert_review import reports
from dcatpfi_tools import service_combined as bridge, service_dedicated_worker as worker
from fault_injection.b3.service_expert_layers import decode_layers, encode_layers
from tools.service_validation import build_dedicated, combined_trial as trial, visual_cases as cases

BOUND = dict(PROFILE, exercise=cases.BOUND_CYCLES)


class BoundCycles(unittest.TestCase):
    def setUp(self):
        env = self.enterContext(patch.dict(os.environ, DCAT_SERVICE_PROFILE='q4',
                                           DCAT_DEDICATED_DP='isolated-q4-2x1'))
        env.pop('DCAT_DEDICATED_TASK', None)

    def test_original_grant_is_independent_of_discovery(self):
        from tools.service_validation.paired_text_archive import _bound_cycle_grant
        norm='b3.row18.norm_output'
        names={k:k for k in (*cases.EXTENDED_NAMES,norm,*cases.CACHE_DELTA_NAMES)}
        self.assertEqual(set(_bound_cycle_grant(names,cases.BOUND_NAMES,norm)),
                         {*cases.BOUND_NAMES,norm})
        for plans,text in ((cases.BOUND_NAMES[1:],norm),(cases.EXTENDED_NAMES,norm),
                           (cases.BOUND_NAMES,cases.CACHE_DELTA_NAMES[0])):
            with self.assertRaisesRegex(ValueError,'DECLARED_BOUND_PLANS'):
                _bound_cycle_grant(names,plans,text)

    def test_joint_witness_needs_stable_common_prefix(self):
        from tools.service_validation import combined_review as review
        previous, opts = reports(1)
        current, _ = reports(3, clipped=True)
        review._shared_prefix(current, previous, 1)
        later, _ = reports(5, clipped=True)
        review._shared_prefix(later, current, 1)
        for early, late, n in (([],current,1), (previous,current,0), (previous,current,2),
                               (previous,current[:-1],1), (current,current,1)):
            with self.assertRaisesRegex(ValueError,'BOUND_PREFIX'):
                review._shared_prefix(late, early, n)
        for key,value in (('detail_limit',None),('detail_limit','unknown'),
                          ('replayed_steps',0),('records',[]),('sample_complete',True)):
            bad = deepcopy(current)
            bad[1][key] = value
            with self.assertRaisesRegex(ValueError,'BOUND_PREFIX'):
                review._shared_prefix(bad, previous, 1)
        bad = deepcopy(current)
        bad[0]['records'][0] += 'stale'
        with self.assertRaisesRegex(ValueError,'BOUND_PREFIX'):
            review._shared_prefix(bad, previous, 1)
        # Stream totals cannot supply the missing paired witness.
        proof = dict(mode='shared_int8', epoch=opts['epoch'], placement=opts['layout'].identity,
                     steps=1, expert_joint_slots=[1,1])
        for mode, prefix in (('saturation',proof), ('shared_int8',None),
                             ('shared_int8',dict(proof,epoch='stale')),
                             ('shared_int8',dict(proof,expert_joint_slots=[1,0]))):
            with self.assertRaisesRegex(ValueError,'BOUND_SHARED_WITNESS'):
                review.shared_continuation(current, [], previous, prefix, mode=mode, **opts)

    def test_exercise_is_not_a_product_task(self):
        entry = read_trial(BOUND)
        self.assertEqual(tuple(entry['EXERCISES']), worker.scope())
        self.assertEqual(worker.scope(), cases.BOUND_NAMES)
        self.assertEqual(entry['FILTER'], {})
        self.assertFalse(entry['paired_control']())
        self.assertFalse(entry['SOAK'])
        records = [dict(fixture.combined.temporary_contract(n), public=entry['PUBLIC'][n])
                   for n in reversed(cases.BOUND_NAMES)]
        selected = trial.contracts(records, entry['ORDER'], entry['PUBLIC'])
        self.assertEqual([r['row'] for r in selected], [9, 20, 11])
        for wrong in (records[1:], records * 2, [dict(r, recovery='release_private') for r in records]):
            with self.assertRaisesRegex(ValueError, 'BOUND_MANIFEST'):
                trial.contracts(wrong, entry['ORDER'], entry['PUBLIC'])
        with self.assertRaises(ValueError):
            read_trial(PROFILE)
        with patch.dict(os.environ, DCAT_DEDICATED_TASK='q4-combined'):
            with self.assertRaisesRegex(ValueError, 'BOUND_TASK'):
                read_trial(BOUND)
            self.assertEqual(read_trial(PROFILE)['EXERCISES'], [bridge.saturation()])

    def test_exclusive_profile_and_shell(self):
        for changes in (dict(combined=False), dict(saturation_soak=True), dict(api_count=2),
                        dict(ep_stack=True), dict(tp_sum=True), dict(route_waves=True),
                        dict(bound_cycles=1), dict(quant_sample=True), dict(dp_weight_layers='3')):
            with self.assertRaises(ValueError):
                options = dict(combined=True, bound_cycles=True, api_count=1)
                build_dedicated.stage(None, None, **dict(options, **changes))
        for updates in (dict(api_count=2), dict(protocol='q4-dp-queries'), dict(measurement='other')):
            with self.assertRaises(ValueError):
                read_trial(dict(BOUND, **updates))
        shell = Path(build_dedicated.__file__).with_name('dedicated_entry.sh').read_bytes()
        self.assertNotIn(b'\r', shell)
        branch=shell.decode().split(cases.BOUND_CYCLES+')',1)[1].split(';;',1)[0].strip()
        self.assertTrue(branch.startswith('[[ -z "${DCAT_DEDICATED_TASK+x}" ]]'))
        self.assertNotIn('DCAT_DEDICATED_TASK=',branch)
        self.assertIn('if [[ -e model.sha256 || -e q4.model.json ]]',branch)
        self.assertLess(branch.index('read -r DCAT_MODEL_SHA256 < model.sha256'),
                        branch.index('export DCAT_MODEL_SHA256 DCAT_MODEL_FILE=/trial/q4.model.json'))
        self.assertIn(cases.SATURATION_SOAK + ') export DCAT_DEDICATED_TASK="$protocol"', shell.decode())

    def test_real_startup_bindings_still_require_a_grant(self):
        f = fixture.Combined()
        self.addCleanup(f.doCleanups)
        f.build(column=False)
        bindings = []
        for name in cases.BOUND_NAMES:
            rows = [fixture.combined.capture(a, b, name) for a, b in f.pairs]
            sites = [dict(row, site=bridge.site(name), witness=row['binding'],
                          reason='ValueError SERVICE_READ_ONLY') for row in rows]
            proof = trial.selection(sites, f.owners, f.ids, name)
            self.assertFalse(proof['qualification_granted'] or proof['executable'])
            self.assertEqual(not proof['missing'], name == cases.BOUND_NAMES[1])
            bindings.append(proof['binding'])
            for bad in (sites[:-1], sites[::-1], [dict(sites[0], site='other'), sites[1]],
                        [dict(sites[0], permit='unexpected'), sites[1]]):
                with self.assertRaises(ValueError):
                    trial.selection(bad, f.owners, f.ids, name)
        self.assertEqual(len(set(bindings)), 3)

    def test_exact_inputs_and_stop_before_enable(self):
        images = build_dedicated.fixtures()
        entry = read_trial(BOUND)
        exercise = entry['exercise']
        for name in entry['ORDER']:
            waves = cases.bound_waves(name)
            hashes = cases.bound_hashes(images, name)
            if name == cases.BOUND_NAMES[1]:
                self.assertEqual(waves, [[0,1],[2],[4,5]])
                self.assertEqual(cases.bound_request(images, name, 1)['truncate_prompt_tokens'], 93)
                self.assertNotIn('truncate_prompt_tokens', cases.bound_request(images, name, 0))
            else:
                self.assertEqual(waves, cases.route_waves()[:3])
                self.assertEqual(hashes, cases.route_hashes(images)[:3])
            for registry in (False, True):
                observed = []
                def baseline(label, indices, *, variant, **kwargs):
                    self.assertTrue(label.endswith('-base'))
                    self.assertEqual((variant, indices), (name, waves[0]))
                    return [dict(input_sha256=h) for h in hashes[0]]
                def command(label, argv):
                    observed.append(argv)
                    if label.endswith('-open'):
                        raise ValueError('STOP_AT_OPEN')
                with patch.object(entry['cases'], 'images', return_value=images), \
                        patch.dict(exercise.__globals__, infer=baseline, command=command):
                    with self.assertRaisesRegex(ValueError, 'STOP_AT_OPEN'):
                        exercise(name, registry)
                public = entry['PUBLIC'][name]
                self.assertEqual(observed[-1], ['dcatpfi-registry', 'enable', entry['section'](public)]
                                 if registry else ['dcat', 'inject', public])

    def test_archive_binds_input_to_role_and_actual_source(self):
        from tools.service_validation import combined_review as review
        images = build_dedicated.fixtures()
        record = {n: dict(indices=cases.bound_waves(n), hashes=cases.bound_hashes(images, n))
                  for n in cases.BOUND_NAMES}
        plans = review.bound_plans(BOUND, images, record)
        a, b, _ = cases.BOUND_NAMES
        self.assertEqual(plans[b]['registry'], [[0, 1], [2], [4, 5]])
        self.assertNotEqual(plans[b]['hashes'][1], plans[a]['hashes'][1])
        with self.assertRaisesRegex(ValueError, 'BOUND_INPUTS'):
            review.bound_plans(BOUND, images, {**record, b: record[a]})
        rows, options = reports(3)
        qsa = []
        for r, rank in zip(rows, options['owners'].members, strict=True):
            visits = decode_layers(r, rank, options['paths'])[0]
            frames = [deepcopy(x['frame']) for x in visits if not x['frame']['dummy']]
            qsa.append(dict(replica_axis=dict(steps=frames, omitted=0)))
        proof = review.bound_reads(rows, qsa, None, mode='saturation', **options)
        self.assertEqual(proof['admitted_roles'], ['w13'])
        with self.assertRaisesRegex(ValueError, 'BOUND_PREFIX'):
            review.bound_reads(rows, [dict(qsa[0], replica_axis=dict(omitted=1)),qsa[1]], None,
                               mode='saturation', **options)
        frame = next(x['replica_axis']['steps'][0] for x in qsa if x['replica_axis']['steps'])
        frame['slots'][0] += 1
        with self.assertRaisesRegex(ValueError, 'BOUND_LOCAL_SOURCES'):
            review.bound_reads(rows, qsa, None, mode='saturation', **options)

    def test_mixed_cycles_cannot_be_stitched(self):
        results = []
        for name in cases.BOUND_NAMES:
            for binary in ('dcat', 'dcatpfi-registry'):
                key = ['probe', 'fixture', len(results)+1, name]
                results.append(dict(name=name, owner=dict(key=key, name=name, owner=key[1]),
                                    entry=binary, same_instance_combined=True, audit=True))
                trial.check_order(results)
        for i, value in ((0, 'new-service'), (1, 'other'), (2, 1), (3, bridge.saturation())):
            wrong = deepcopy(results)
            wrong[-1]['owner']['key'][i] = value
            with self.assertRaisesRegex(ValueError, 'BOUND_SEQUENCE'):
                trial.check_order(wrong)
        for wrong in (results[1:], results[::-1], [dict(results[0], audit=False)]):
            with self.assertRaisesRegex(ValueError, 'BOUND_SEQUENCE'):
                trial.check_order(wrong)

    def test_declared_service_orders_both_text_cycles_between_projection_pairs(self):
        text='b3.row18.norm_output'
        names=list(cases.BOUND_NAMES)
        names.insert(1,text)
        done=[]
        for name in names:
            for entry in ('dcat','dcatpfi-registry'):
                key=['bound','fixture',len(done)+1,name]
                done.append(dict(name=name,entry=entry,owner=dict(key=key,owner=key[1],name=name),
                                 audit=True,continued=True,same_instance_combined=name!=text))
                trial.check_order(done,text=text)
        for altered in (done[:2]+done[4:],done[:3]+done[4:],
                        done[:2]+[dict(done[2],continued=False)],
                        done[:4]+[dict(done[4],same_instance_combined=False)]):
            with self.assertRaisesRegex(ValueError,'BOUND_SEQUENCE'):
                trial.check_order(altered,text=text)
        with self.assertRaisesRegex(ValueError,'BOUND_COUNT'):
            trial.check_order(done)

    def test_clean_tickets_cannot_cross_branch_or_worker(self):
        from tools.service_validation.combined_review import clean_bindings
        f = fixture.Combined()
        self.addCleanup(f.doCleanups)
        f.build(column=False)
        members = f.owners.members
        sites = {str(r['rank']): r for r in f.rows}
        # Same independent applied.scope and final.ticket fields as the two
        # qprod184c CLI and registry receipts. Values come from the CPU binding.
        applied = [dict(rank=s['rank'], boot=s['boot'],
                        branches={k: dict(scope=s[k]['ticket']) for k in trial.BRANCHES},
                        final=dict(rank=s['rank'], boot=s['boot'],
                                   branches={k: dict(ticket=s[k]['ticket']) for k in trial.BRANCHES}))
                   for s in f.rows]
        clean_bindings(sites, applied, members)
        for i in range(len(members)):
            for role in trial.BRANCHES:
                cross = deepcopy(applied)
                cross[i]['branches'][role]['scope'] = applied[1-i]['branches'][role]['scope']
                with self.assertRaisesRegex(ValueError, 'COMBINED_CLEAN_TICKET'):
                    clean_bindings(sites, cross, members)
                stale = deepcopy(applied)
                stale[i]['final']['branches'][role]['ticket'] = 'stale'
                with self.assertRaisesRegex(ValueError, 'COMBINED_CLEAN_TICKET'):
                    clean_bindings(sites, stale, members)
        applied[0]['branches']['qsa']['scope'] = applied[0]['branches']['expert']['scope']
        with self.assertRaisesRegex(ValueError, 'COMBINED_CLEAN_TICKET'):
            clean_bindings(sites, applied, members)

    def test_previous_prompt_and_cache_may_not_cancel_each_other(self):
        from tools.service_validation.combined_review import previous_usage, linear
        def response(index, prompt, cached):
            usage = dict(prompt_tokens=prompt, completion_tokens=4,
                         prompt_tokens_details=dict(cached_tokens=cached))
            return dict(index=index, tokens=[1, 2, 3, 4], response=dict(usage=usage))
        cold = [response(0, 101, 0), response(1, 93, 0)]
        hot = [response(0, 101, 16), response(1, 93, 32)]
        self.assertEqual([r['cached_tokens'] for r in previous_usage(cold)], [0, 0])
        self.assertEqual([r['cached_tokens'] for r in previous_usage(hot)], [16, 32])
        self.assertEqual(previous_usage([response(5, 93, 16)])[0]['prompt_tokens'], 93)
        drift = [cold[0], response(1, 94, 1)]
        self.assertEqual(linear.work(cold), linear.work(drift))
        for invalid in (drift, [response(4, 93, 0)], [response(1, 93, 93)],
                        [response(1, 93, None)], [response(1, 93, -1)]):
            with self.assertRaisesRegex(ValueError, 'BOUND_PREVIOUS_USAGE'):
                previous_usage(invalid)

    def test_short_probes_require_actual_progress_and_keep_w2_gap(self):
        observations = []
        for n in (1, 2, 3):
            rows, _ = reports(n)
            observations.append(dict(progress=cases.saturation_progress(rows, expert=True),
                                     hits=[r['attempts']['hits'] for r in rows],
                                     readers=[r['readers'] for r in rows]))
        last = dict(ranks=[dict(value=dict(report=dict(branches=dict(expert=r), expert_totals=r)))
                           for r in rows], combined=dict(missing=[dict(role='w2', reason='FUSED_SOURCE_UNEXPOSED')]))
        proof = trial._short_proof(last, cases.BOUND_NAMES[0], 'expert', observations)
        self.assertEqual(proof['changed_waves'], [0, 1, 2])
        self.assertEqual(proof['requested'], [1, 2, 8])
        stagnant = deepcopy(observations)
        for w in stagnant:
            w['hits'] = observations[0]['hits']
        with self.assertRaisesRegex(ValueError, 'BOUND_NO_CONTINUATION'):
            trial._short_proof(last, cases.BOUND_NAMES[0], 'expert', stagnant)
        last['combined']['missing'] = []
        with self.assertRaisesRegex(ValueError, 'BOUND_OPAQUE_W2'):
            trial._short_proof(last, cases.BOUND_NAMES[0], 'expert', observations)

    def test_previous_request_axis_and_returned_bytes(self):
        _, _, state = previous.PreviousComposite().replay(0, 0)
        expert = state['branches']['expert']
        totals = {k: sum(s['changed'][k] for s in expert['stream']) for k in ('w13', 'w2')}
        state['expert_totals'] = dict(changed=totals, adjacent=sum(s['adjacent'] for s in expert['stream']))
        proof = trial._previous(state)
        self.assertEqual(proof['eligible_requests'], 1)
        self.assertEqual(proof['changed_restored'], totals)
        self.assertGreater(proof['w2_restored_bytes'], 0)
        for field in ('slots', 'requests', 'counts'):
            wrong = deepcopy(state)
            wrong['branches']['qsa']['replica_axis']['steps'][0][field].reverse()
            with self.assertRaisesRegex(ValueError, 'BOUND_PREVIOUS_AXIS'):
                trial._previous(wrong)
        paths = expert['paths']
        layers = decode_layers(expert, state['rank'], paths)
        layers[0][0]['reads'][1].pop('restored_packet_bytes')
        expert.update(encode_layers(expert['epoch'], state['rank'], paths, layers, columns=True))
        with self.assertRaisesRegex(ValueError, 'BOUND_W2_RESTORE'):
            trial._previous(state)
