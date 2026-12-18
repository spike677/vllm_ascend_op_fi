"""A change in one rank, path, stage or wave must not mask its peers."""
import unittest

from tools.service_validation.expert_observations import observe


def _previous(rank, pairs, w13, w2):
    def read(role, changed):
        return dict(role=role, valid=5, eligible=pairs, changed=changed, restored=changed,
                    consumer_reads=1, source_intact=True)

    route = dict(layer=3, physical=0, mapping='replay_cursor', adjacent=pairs,
                 reads=[read('w13', w13), read('w2', w2)])
    return dict(rank=rank, value=dict(report=dict(
        routes=[route], events=dict(readers=2, restored=w13+w2), changed_rows={'p': w13+w2})))


def _rows(first, second):
    return observe('v41-batched-routed', 'b3.input_buffer_swap',
                   dict(identity=[dict(rank=3), dict(rank=1)],
                        ranks=[first, second]))['expert_observations']


class ExpertReads(unittest.TestCase):
    def test_unchanged_skipped_and_changed(self):
        rows = _rows(_previous(3, 2, 2, 0), _previous(1, 0, 0, 0))
        self.assertEqual([r['rank'] for r in rows], [3, 1])
        self.assertEqual([s['observation'] for r in rows for s in r['reads']],
                         ['changed', 'eligible_unchanged', 'no_eligible_rows', 'no_eligible_rows'])
        self.assertEqual([s['restored'] for s in rows[0]['reads']], [2, 0])
        self.assertEqual(rows[0]['reads'][0]['physical'], 0)

    def test_invalid_route(self):
        good = _previous(3, 1, 1, 1)
        for change in [dict(role='w13'), dict(consumer_reads=0), dict(eligible=3),
                       dict(changed=True), dict(restored=0), dict(source_intact=False)]:
            bad = _previous(1, 1, 1, 1)
            bad['value']['report']['routes'][0]['reads'][1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                _rows(good, bad)
        with self.assertRaisesRegex(ValueError, 'GROUP'):
            _rows(good, good)

    def test_replayed_and_direct_must_not_be_merged(self):
        records = [[3, 0, 'replay_cursor', 8, 1, {'gate': 8, 'down': 7}, None],
                   [3, 3, 'direct', 1, 0, {'gate': 1, 'down': 0}, None]]
        report = dict(events=dict(target_reads=4, scaled_rows=16),
                      batch_axis=dict(steps=[dict(reads=[rec]) for rec in records]))
        query = dict(identity=[dict(rank=4)], ranks=[dict(rank=4, value=dict(report=report))])
        result = observe('v41-batched-shared', 'scale_transfer_corruption', query)
        rows = result['expert_observations'][0]['reads']
        self.assertEqual([(s['physical'], s['changed']) for s in rows if s['reader']=='down'],
                         [(0, 7), (3, 0)])
        report['events']['scaled_rows'] = 15
        with self.assertRaisesRegex(ValueError, 'SCALED'):
            observe('v41-batched-shared', 'scale_transfer_corruption', query)

    def test_different_boot_owners_do_not_share_activity(self):
        def owner(rank, alive):
            read = dict(valid=alive, eligible=alive, changed=alive, restored=alive,
                        source_intact=True, consumer_reads=1)
            row = dict(adjacent=alive, reads=[dict(read, role=r) for r in ('w13', 'w2')])
            report = dict(records=[row], active_pairs=alive, changed=dict(w13=alive, w2=alive))
            return dict(rank=rank, value=dict(report=report))
        group = dict(identity=[dict(rank=0), dict(rank=1)], ranks=[owner(0, 1), owner(1, 0)])
        out = observe('q4-ep-previous', 'input_buffer_swap', group)['expert_observations']
        self.assertEqual([r['reads'][0]['active_records'] for r in out], [1, 0])
        group['ranks'][1]['value']['report']['changed']['w13'] = 1
        with self.assertRaisesRegex(ValueError, 'OWNER'):
            observe('q4-ep-previous', 'input_buffer_swap', group)

    def test_disjoint_scopes_and_versions_are_not_extra_rows(self):
        from tools.service_validation.projection_coverage import combine
        def sample(run, version):
            contract = dict(row=20, name='previous', version=version)
            pair = dict(contract=contract, reviewed_selected_paths=False, entries=[])
            return dict(run=run, archive_sha=run, model='test', pairs=[pair])
        summary = combine([sample('a', 1), sample('b', 1), sample('c', 2)])
        self.assertFalse(summary['qualification_granted'])
        s = summary['stats']['test']
        self.assertEqual((s['distinct_rows_tested'], s['distinct_variants_tested'],
                          s['scoped_pairs'], s['selected_paths_pairs']), (1, 2, 3, 0))
