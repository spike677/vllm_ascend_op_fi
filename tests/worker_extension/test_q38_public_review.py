import copy
import unittest
from review_public_integrated import closure, check_counts, full_trace


def receipt():
    workers = [dict(rank=r, pid=100+r, model_instance_id=f'm{r}',
                    process_start_identity=f'p{r}', worker_start_identity=f'w{r}') for r in (0, 1)]
    observation = dict(all_finite=True, completed=True,
                       output=[dict(hidden='a'*64, logits='b'*64, finite=True) for _ in range(4)])
    scopes = []
    for i in range(2):
        ranks = [dict(rank=r, coverage=dict(observed=3, eligible=3, attempted=3, applied=3,
                 changed=2, consumed=3, restored=3, failed=0)) for r in (0, 1)]
        canary = [dict(rank=r, observations=[copy.deepcopy(observation), copy.deepcopy(observation)])
                  for r in (0, 1)]
        scopes.append(dict(scope=i, workers=copy.deepcopy(workers),
            requests=[dict(result=dict(ranks=ranks))],
            disable=dict(cleanup=dict(unregister=[dict(worker=copy.deepcopy(w),
                response=dict(provider_state=dict(owner=f'owner-{i}-{w["rank"]}'))) for w in workers]),
                canary=dict(before=copy.deepcopy(canary), after=copy.deepcopy(canary)))))
    return dict(scopes=scopes)


class PublicReview(unittest.TestCase):
    def test_effect_cannot_borrow_another_workers_recovery(self):
        from review_public_integrated import join_effect_workers
        scopes=closure(receipt())
        effect=dict(scopes=[dict(worker_identity=copy.deepcopy(scopes[0]['workers'])) for _ in range(2)])
        join_effect_workers(effect,scopes)
        effect['scopes'][1]['worker_identity'][1]['model_instance_id']='another-model'
        with self.assertRaisesRegex(ValueError,'EFFECT_WORKERS_DIFFER_FROM_RECOVERY'):
            join_effect_workers(effect,scopes)

    def test_equal_writes_are_not_failures(self):
        self.assertEqual(len(closure(receipt())), 2)

    def test_new_worker_cannot_reuse_two_scope_label(self):
        r=receipt(); r['scopes'][1]['workers'][0]['pid']=999
        with self.assertRaisesRegex(ValueError, 'WORKERS_CHANGED'):
            closure(r)

    def test_cleanup_from_different_worker_rejected(self):
        r=receipt(); r['scopes'][0]['disable']['cleanup']['unregister'][0]['worker']['pid']=999
        with self.assertRaisesRegex(ValueError, 'CLEANUP_WORKER'):
            closure(r)

    def test_good_health_cannot_hide_bad_off(self):
        r=receipt()
        r['scopes'][0]['disable']['canary']['after'][0]['observations'][0]['output'][3]['logits']='c'*64
        with self.assertRaisesRegex(ValueError, 'OFF_HEALTH_FULL_OUTPUT_NOT_EXACT'):
            closure(r)

    def test_top5_or_single_step_is_not_full_logits(self):
        r=receipt(); r['scopes'][0]['disable']['canary']['after'][0]['observations'][0]['output'].pop()
        with self.assertRaisesRegex(ValueError, 'FOUR_FULL_OUTPUT_STEPS_REQUIRED'):
            closure(r)

    def test_failed_and_impossible_count_rejected(self):
        c=receipt()['scopes'][0]['requests'][0]['result']['ranks'][0]['coverage']
        for update in ({'failed': 1}, {'changed': 4}, {'attempted': 2}, {'observed': True}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                check_counts(dict(c, **update))

    def test_batch_canary_requires_each_of_eight_serial_prompts(self):
        values=[dict(hidden='a'*64,logits='b'*64,finite=True) for _ in range(4)]
        observation=dict(all_finite=True,canary_protocol='SERIAL_B1_FIXED_PROMPT_ORDER_V1',
                         output=[copy.deepcopy(values) for _ in range(8)])
        self.assertEqual(len(full_trace(observation)),32)
        observation['output'][-1].pop()
        with self.assertRaisesRegex(ValueError,'B8_SERIAL_FOUR_STEPS_PER_PROMPT_REQUIRED'):
            full_trace(observation)


if __name__ == '__main__':
    unittest.main()
