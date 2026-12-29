"""Counterexamples for historical Qwen4 evidence. No device or live service."""
from copy import deepcopy
import json
import os
from pathlib import Path
from unittest import TestCase

from tools.service_validation import paired_limits as audit


class ContrastTests(TestCase):
    def test_prefix_uses_current_generated_input(self):
        prompt = [400, 51, 52]
        tokens = [53, 54, 55]
        self.assertEqual(audit.prefix_at(prompt, tokens, 4), [400, 51, 52, 53, 54])
        self.assertNotEqual(audit.prefix_at(prompt, [53, 1, 55], 4),
                            audit.prefix_at(prompt, tokens, 4))
        with self.assertRaisesRegex(ValueError, 'POSITION'):
            audit.prefix_at(prompt, tokens, 6)

    def test_equal_pages_or_equal_prefix_cannot_replace_operands(self):
        row = dict(query='q', k='k', v='v', keys=4, key_order='o', scale=0.0625,
                   dtype='bf16', sink=None, q_shape=[1, 8, 256], sparse_shape=[1, 1, 512],
                   path='gbsa', mode=1, residual=1, direct=True, blocks=[1, 4],
                   metadata_shape=[1024], raw='a', pages=[[0, 1]])
        pair = audit.classify(row, dict(row, k='other', raw='b'))
        self.assertEqual(pair['differing_operands'], ['k'])
        self.assertFalse(pair['physical_pages_changed'])
        self.assertTrue(pair['output_changed'])
        pair = audit.classify(row, dict(row, key_order='new', pages=[[0, 2]]))
        self.assertEqual(pair['differing_operands'], ['key_order'])
        self.assertTrue(pair['physical_pages_changed'])
        pair = audit.classify(row, dict(row, path='gbsa_union', blocks=[8, 4],
                                        residual=0, mode=3, sparse_shape=[1, 1, 4104]))
        self.assertTrue(pair['shape_changed'] and pair['path_changed'])
        self.assertFalse(pair['differing_operands'])
        self.assertTrue(audit.classify(row, dict(row, direct=False))['path_changed'])

    def test_counters_reject_missing_boot_member_and_drops(self):
        identity = [dict(rank=r, boot=str(r)) for r in (0, 1)]
        trace = dict(calls=2, read_only=True, pending=False, dropped=0, failed=None)
        state = dict(identity=deepcopy(identity), active_key=None, ranks=[
            dict(rank=r, ok=True, value=dict(trace=trace)) for r in (0, 1)])
        self.assertEqual(audit.trace_counts(state, identity), {0: 2, 1: 2})
        with self.assertRaisesRegex(ValueError, 'IDENTITY'):
            audit.trace_counts(dict(state, ranks=state['ranks'][:1]), identity)
        state['identity'][1]['boot'] = 'replaced'
        with self.assertRaisesRegex(ValueError, 'IDENTITY'):
            audit.trace_counts(state, identity)
        state['identity'] = deepcopy(identity)
        trace['dropped'] = 1
        with self.assertRaisesRegex(ValueError, 'TRACE'):
            audit.trace_counts(state, identity)

    def test_dispatch_identity_precedes_execution(self):
        with self.assertRaisesRegex(ValueError, 'LIMITS_QSA_SOURCE'):
            audit.dispatch_replay({'q2': b'not valid source'})

    def test_only_complete_post_counter_calls_belong_to_the_request(self):
        members = [dict(rank=r, boot=str(r), tp=[0, 1]) for r in (0, 1)]
        def snapshot(n):
            trace = dict(calls=n, read_only=True, dropped=0, failed=None, pending=False)
            return json.dumps(dict(identity=members,active_key=None,ranks=[
                dict(rank=r,ok=True,value=dict(trace=trace)) for r in (0,1)])).encode()
        files = {'device/survey-before.json': snapshot(1), 'device/survey-after-0.json': snapshot(2),
                 'device/survey-0.json': b'one', 'device/survey-0.raw': b'two'}
        sample = dict(request_sha256=audit.sha(b'one'),response_sha256=audit.sha(b'two'),steps={})
        survey = dict(protocol='projection-survey-v1', injections=0, qualified=False,
                      business=[sample],jsonl_sha256={})
        for member in members:
            r = member['rank']
            calls = [dict(member,call=i,site='language_model.lm_head',truncated=False,
                          qualified=False,bias=False,applications=[dict(bias=False,truncated=False)])
                     for i in range(2)]
            path = f'device/projection-{r}.jsonl'
            files[path] = b'\n'.join(json.dumps(c).encode() for c in calls)
            survey['jsonl_sha256'][path] = audit.sha(files[path])
            sample['steps'][str(r)] = [{k:v for k,v in calls[1].items() if k!='boot'}]
        self.assertEqual(audit.text_projection(files,survey)['1']['calls'],2)
        # Both calls have the same bias flag. An earlier one cannot stand in
        # for the measured request, even if the sibling rank is correct.
        sample['steps']['1'][0]['call'] = 0
        with self.assertRaisesRegex(ValueError,'HEAD_STEPS'):
            audit.text_projection(files,survey)
        sample['steps']['1'][0]['call'] = 1
        files['device/survey-0.raw'] = b'other'
        with self.assertRaisesRegex(ValueError,'HEAD_REQUEST'):
            audit.text_projection(files,survey)
        files['device/survey-0.raw'] = b'two'
        calls[1]['applications'][0]['truncated'] = True
        files[path] = b'\n'.join(json.dumps(c).encode() for c in calls)
        survey['jsonl_sha256'][path] = audit.sha(files[path])
        with self.assertRaisesRegex(ValueError,'LIMITS_HEAD$'):
            audit.text_projection(files,survey)

    def test_compact_and_interleaved_dispatch(self):
        default = Path(__file__).resolve().parents[2] / '.codex-tmp/review21'
        root = Path(os.environ.get('DEMONCAT_TEST_DISPATCH_MIRRORS', default))
        paths = {stack: root / stack / 'vllm_ascend/models/qwen4_exp/attention_dispatch.py'
                 for stack in ('q2', 'q3')}
        if not all(p.exists() for p in paths.values()):
            self.skipTest('Developer mirrors unavailable')
        result = audit.dispatch_replay({k: p.read_bytes() for k, p in paths.items()})
        self.assertEqual(result['adjacent_prefills'], [['multi', 0, 9], ['standard', 10, 10]])
        self.assertEqual(result['separated_prefills'],
                         [['single', 0, 2], ['single', 4, 10], ['standard', 3, 3]])
        self.assertEqual(result['lanes'], ((0, 1, 2, -1, -1, -1, -1, -1),
                                           (3, 4, 5, 6, 7, 8, 9, -1)))
        self.assertEqual(result['missing_union_symbol'], [['standard', 0, 10]])
        self.assertEqual(result['after_fallback'], result['missing_union_symbol'])

    def test_fc1_cast_before_gelu_is_not_narrow_accumulation(self):
        import torch
        from fault_injection.b3.service_matmul_ops import cast_boundary

        # Three synthetic rows, one output column, same K as the historical header.
        x = torch.zeros((3, 4608), dtype=torch.bfloat16)
        x[:, :4] = torch.tensor([[256, 1, 0, 0], [256, 1, -256, 256],
                                  [256, 2, 0, 0]], dtype=x.dtype)
        product = x.float() @ torch.ones((4608, 1))
        bias = torch.tensor([-256], dtype=x.dtype)
        late, early = cast_boundary(product, bias, dtype=x.dtype)
        self.assertEqual(late.flatten().tolist(), [1, 1, 2])
        self.assertEqual(early.flatten().tolist(), [0, 0, 2])
        self.assertGreater(torch.nn.functional.gelu(late.float())[0, 0].item(), 0.8)
        self.assertEqual(torch.nn.functional.gelu(early.float())[0, 0].item(), 0.0)
        # With exact final product 1, moving the cast changes nothing. Narrow
        # accumulation would lose one at the second addition with this order.
        x[1, 3] = 0
        late, early = cast_boundary(x[1:2].float() @ torch.ones((4608, 1)),
                                    torch.zeros(1), dtype=x.dtype)
        self.assertEqual((late.item(), early.item()), (1, 1))
        self.assertEqual(((x[1, 0] + x[1, 1]) + x[1, 2]).item(), 0)
