import copy
import unittest
from dcatpfi_tools.b3_inject_proof import proof, clean_audit, ProofRejected


def fixture(kind='transient', handler='gain256'):
    members = (0, 1)
    initial, statuses, frames = [], [], []
    for rank in members:
        value = dict(owner='this', generation=3, recipe_sha256='digest', requests=['cmpl-new-0'],
            targets=[dict(name='layer0', applied=1 if kind == 'weight' else 0, consumed=0, failed=0)],
            vocabulary_guards={}, audit={'recovery_required': False}, failure=None)
        initial.append(dict(rank=rank, ok=True, value=copy.deepcopy(value)))
        value['targets'][0].update(applied=1, consumed=1)
        statuses.append(dict(rank=rank, ok=True, value=value))
        frames.append(dict(rank=rank, ok=True, value=dict(complete=True, dropped=0,
            count_columns=['applied', 'consumed', 'failed'], frames=[dict(rank=rank, owner='this',
                generation=3, recipe_sha256='digest', sequence=10, scheduled={'cmpl-new-0': 8},
                failure=None, target_count_delta=[[0 if kind == 'weight' else 1, 1, 0]])])))
    return dict(statuses=statuses, frames=frames, members=members, owner='this', generation=3,
        recipe=dict(kind=kind, handler=handler), digest='digest', request_ids=['cmpl-new-0'], initial=initial)


class InjectProofTests(unittest.TestCase):
    def test_both_transient_and_persistent_writes_need_new_consumption(self):
        for kind in ('transient', 'weight', 'kv', 'native_attention'):
            value = fixture(kind)
            self.assertEqual(proof(**value)['status'], 'HIT_AND_CONSUMER_PROVEN')
            value['statuses'][1]['value']['targets'][0]['consumed'] = 0
            value['frames'][1]['value']['frames'][0]['target_count_delta'][0][1] = 0
            with self.assertRaisesRegex(ProofRejected, 'CONSUMER_NOT_OBSERVED'):
                proof(**value)

    def test_keeps_exact_frame_schedule_and_counts_for_independent_kv_review(self):
        value=fixture(kind='kv')
        result=proof(**value)
        for rank in result['ranks']:
            self.assertEqual(rank['frame_records'],[dict(sequence=10,
                scheduled={'cmpl-new-0':8},target_count_delta=[[1,1,0]])])
        value['frames'][0]['value']['frames'][0]['scheduled']['cmpl-new-0']=99
        self.assertEqual(result['ranks'][0]['frame_records'][0]['scheduled']['cmpl-new-0'],8)

    def test_existing_point_not_executed_is_not_success(self):
        value = fixture()
        for item in value['statuses']:
            item['value']['targets'][0].update(applied=0, consumed=0)
        for item in value['frames']:
            item['value']['frames'][0]['target_count_delta'] = [[0, 0, 0]]
        with self.assertRaises(ProofRejected):
            proof(**value)

    def test_old_owner_generation_request_or_counter_cannot_be_reused(self):
        changes = [lambda x: x['statuses'][0]['value'].update(owner='old'),
            lambda x: x['statuses'][0]['value'].update(generation=2),
            lambda x: x['frames'][0]['value']['frames'][0].update(scheduled={'cmpl-old-0': 8}),
            lambda x: x['initial'][0]['value']['targets'][0].update(consumed=1),
            lambda x: x['statuses'][0]['value']['targets'][0].update(applied=2),
            lambda x: x['frames'][0]['value'].update(dropped=1),
            lambda x: x['frames'][0]['value']['frames'][0].update(failure='failed')]
        for change in changes:
            value = fixture(); change(value)
            with self.assertRaises(ProofRejected):
                proof(**value)

    def test_batch_requires_actual_shared_scheduler_frame(self):
        with self.assertRaisesRegex(ProofRejected, 'BATCH_COHORT'):
            proof(**fixture(handler='batch'))
        value = fixture(handler='batch'); value['request_ids'].append('cmpl-new-1')
        for item in value['statuses']:
            item['value']['requests'].append('cmpl-new-1')
        for item in value['frames']:
            item['value']['frames'][0]['scheduled']['cmpl-new-1'] = 8
        self.assertEqual(proof(**value)['status'], 'HIT_AND_CONSUMER_PROVEN')

    def test_vocab_zero_only_for_non_owner_and_group_must_write(self):
        value = fixture(kind='weight', handler='vocabulary_zero')
        for rows in (value['initial'], value['statuses']):
            rows[1]['value']['targets'][0]['applied'] = 0
            rows[1]['value']['vocabulary_guards']['layer0'] = 'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'
        self.assertEqual(proof(**value)['status'], 'HIT_AND_CONSUMER_PROVEN')
        value['recipe']['handler'] = 'other'
        with self.assertRaisesRegex(ProofRejected, 'UNEXPECTED_ZERO_WRITE'):
            proof(**value)

    def test_missing_rank_and_incomplete_audit_refused(self):
        value = fixture(); value['frames'].pop()
        with self.assertRaisesRegex(ProofRejected, 'RANK_SET'):
            proof(**value)
        rows = [dict(rank=r, ok=True, value={'owner': None, 'recovery_required': False}) for r in (0, 1)]
        with self.assertRaisesRegex(ProofRejected, 'AUDIT_NOT_ZERO'):
            clean_audit(rows, (0, 1))

    def test_same_request_with_different_rank_step_is_rejected(self):
        value=fixture()
        value['frames'][1]['value']['frames'][0]['sequence']+=1
        with self.assertRaisesRegex(ProofRejected,'RANK_SCHEDULE_MISMATCH'):
            proof(**value)


if __name__ == '__main__':
    unittest.main()
