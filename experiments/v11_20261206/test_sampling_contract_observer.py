import contextlib
import copy
import types
import unittest

import torch

from fault_injection.b3.sampling_contract_observer import SamplingObserver, EXP, DIV
from fault_injection.b3.sampling_stream_observer import review_stream_calls
from fault_injection.b3.sampling import NoiseMode
from fault_injection.b3.sampling_contract_join import review_pages
from fault_injection.b3.environment import fingerprint
from test_sampling_stream_observer import Stream

PRODUCER, CONSUMER = Stream(1), Stream(2)
CURRENT = CONSUMER


def random_sample(probs, generators):
    global CURRENT
    CURRENT = PRODUCER
    q = torch.empty_like(probs)
    if len(generators) != probs.shape[0]:
        q.exponential_()
    for i, generator in generators.items():
        q[i].exponential_(generator=generator)
    CURRENT = CONSUMER
    CONSUMER.wait_stream(PRODUCER)
    return probs.div_(q).argmax(dim=-1).view(-1)


class SamplingObserverTests(unittest.TestCase):
    def exercise(self, fault):
        probs = torch.softmax(torch.arange(32, dtype=torch.float32).reshape(2, 16) / 8, -1)
        r = types.SimpleNamespace(counts=torch.zeros((1, 3), dtype=torch.int64), failure=None)
        def call(value, generators):
            with NoiseMode(r, value) if fault else contextlib.nullcontext():
                return random_sample(value, generators)
        expected_generators = {i: torch.Generator().manual_seed(42 + i) for i in range(2)}
        expected = call(probs.clone(), expected_generators)
        generators = {i: torch.Generator().manual_seed(42 + i) for i in range(2)}
        runner = types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['p', 'q'], req_id_to_index={'p': 0, 'q': 1}))
        o = SamplingObserver(torch.nn.Module(), runner, rank=0)
        o.configure(random_sample, Stream, lambda s: s.number, lambda: CURRENT, 'noise_bias' if fault else None)
        global_before = torch.random.get_rng_state().clone()
        with o.scope('execute_model', (types.SimpleNamespace(num_scheduled_tokens={'p': 3, 'q': 3}),), {}):
            pass
        with o.scope('sample_tokens', (), {}):
            prepared = probs.clone()
            # Temperature/top-k preparation uses division too. It is outside
            # random_sample and must not be mistaken for its noise consumer.
            prepared.div_(torch.ones_like(prepared))
            actual = call(prepared, generators)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), global_before))
        for i in range(2):
            self.assertTrue(torch.equal(generators[i].get_state(), expected_generators[i].get_state()))
        self.assertEqual(o.errors, [])
        operators = [e for e in o.events if e['kind'] == 'operator']
        producers = [e for e in operators if e['schema'] == EXP]
        self.assertEqual(len(producers), 2)
        self.assertEqual([e['generator_rows'] for e in producers], [[0], [1]])
        division = [e for e in operators if e['schema'] == DIV and 'sampling_call' in e]
        self.assertEqual(len(division), 1)
        self.assertEqual(division[0]['private_noise'], fault)
        self.assertEqual(division[0]['actual_sha256'], division[0]['reference_sha256'])
        stream = [e for e in o.events if e['kind'].startswith('sampling_stream_')]
        review_stream_calls(stream, 1, 2)
        end = [e for e in o.events if e['kind'] == 'sampling_end']
        self.assertEqual(len(end), 1)
        self.assertTrue(end[0]['original_noise_unchanged'])
        o.remove()
        proof = review_pages([o.page(0, 256)], 'noise_bias' if fault else None)
        self.assertEqual(len(proof['calls']), 1)
        return o

    def test_baseline_real_producer_wait_division_without_rng_change(self):
        self.exercise(False)

    def test_fault_private_noise_and_original_rng_unchanged(self):
        self.exercise(True)

    def test_missing_dependency_wrong_generator_and_modified_noise_refuse(self):
        o = self.exercise(True)
        for kind, field, value in [('sampling_end', 'original_noise_unchanged', False),
                ('sampling_stream_end', 'call', -1), ('sampling_begin', 'generator_rows', [0])]:
            page = copy.deepcopy(o.page(0, 256))
            row = next(e for e in page['events'] if e['kind'] == kind)
            row[field] = value
            page['sha256'] = fingerprint({k: v for k, v in page.items() if k != 'sha256'})
            with self.assertRaises(ValueError):
                review_pages([page], 'noise_bias')


if __name__ == '__main__':
    unittest.main()
