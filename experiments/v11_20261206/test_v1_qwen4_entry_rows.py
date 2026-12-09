import dataclasses
from collections import namedtuple
import types
import unittest
import numpy as np
import torch
from dcatpfi_tools.b3_host_entry import api_components, QWEN4_VLLM_VERSION
from fault_injection.b3.readonly_v2_rows import field, request_rows
from fault_injection.b3.contract_observer import ReadonlyObserver
from test_b3_host_entry import modules
from test_contract_observer import ModelWithLogits


@dataclasses.dataclass(slots=True)
class Batch:
    req_ids: object
    num_reqs: object
    idx_mapping_np: object
    num_scheduled_tokens: object
    query_start_loc_np: object
    num_tokens: object = 3
    num_draft_tokens: object = 0


def batch():
    return Batch(['b', 'a'], 2, np.array([5, 2]), np.array([2, 1]), np.array([0, 2, 3]))


class Runner:
    __module__ = 'vllm_ascend.worker.v2.model_runner'

    def __init__(self):
        self.model = ModelWithLogits()
        self.req_states = types.SimpleNamespace(req_id_to_index={'a': 2, 'b': 5, 'idle': 8})
        self.execute_model_state = None

    def prepare_inputs(self, schedule):
        return batch()

    def execute_model(self, schedule):
        prepared = self.prepare_inputs(schedule)
        hidden = self.model(schedule.x)
        self.execute_model_state = namedtuple('ExecuteModelState', 'input_batch hidden')(prepared, hidden)
        return hidden

    def sample_tokens(self, ignored=None):
        state = self.execute_model_state
        self.execute_model_state = None
        return self.model.compute_logits(state.hidden)


class Qwen4EntryTests(unittest.TestCase):
    def test_exact_development_version_selects_common_without_fallback(self):
        table, _, entry = modules()
        table['vllm.entrypoints.common.cli_args'] = table['vllm.entrypoints.launchers.cli_args']
        table['vllm.entrypoints.common.startup'] = table['vllm.entrypoints.serve.utils.api_utils']
        calls = []
        def load(name):
            calls.append(name)
            return table[name]
        parts = api_components(QWEN4_VLLM_VERSION, load)
        self.assertIs(parts[0], entry)
        self.assertIn('vllm.entrypoints.common.startup', calls)
        self.assertNotIn('vllm.entrypoints.launchers.cli_args', calls)
        self.assertEqual(parts[-1], 'vllm.entrypoints.serve.engine.protocol')
        for version in ('0.1.dev1+gother.empty', '0.34.0', '0.32.0+empty'):
            with self.assertRaisesRegex(ValueError, 'UNREVIEWED'):
                api_components(version, load)

    def test_selected_import_error_propagates(self):
        failure = ImportError('dependency missing'); calls = []
        def load(name):
            calls.append(name)
            raise failure
        with self.assertRaises(ImportError) as caught:
            api_components(QWEN4_VLLM_VERSION, load)
        self.assertIs(caught.exception, failure)
        self.assertEqual(len(calls), 1)

    def test_032_only_in_explicit_readonly_selector(self):
        table, _, entry = modules()
        self.assertIs(api_components('0.32.0+empty', table.__getitem__, allow_readonly_032=True)[0], entry)


class V2RowTests(unittest.TestCase):
    def test_slots_state_slots_and_token_ranges_are_distinct(self):
        result = request_rows(Runner(), batch())
        self.assertEqual(result['request_to_row'], {'b': 0, 'a': 1})
        self.assertEqual(result['request_to_state_slot'], {'b': 5, 'a': 2})
        self.assertEqual(result['token_row_ranges'], {'b': [0, 2], 'a': [2, 3]})

    def test_properties_never_called(self):
        class Evil:
            @property
            def req_ids(self):
                raise AssertionError('getter called')
        self.assertIsNone(field(Evil(), 'req_ids'))
        self.assertEqual(request_rows(Runner(), Evil())['status'], 'UNKNOWN')

    def test_mismatch_duplicate_missing_and_invalid_metadata_are_unknown(self):
        for key, value in [('idx_mapping_np', np.array([2, 5])), ('req_ids', ['a', 'a']),
                           ('idx_mapping_np', torch.tensor([5, 2])), ('num_reqs', None),
                           ('idx_mapping_np', np.array([5., 2.]))]:
            with self.subTest(key=key, value=value):
                b = batch(); setattr(b, key, value)
                self.assertEqual(request_rows(Runner(), b)['status'], 'UNKNOWN')

    def test_draft_or_inconsistent_ranges_not_claimed(self):
        for key, value in [('num_draft_tokens', 1), ('num_tokens', 4),
                           ('query_start_loc_np', np.array([0, 1, 3]))]:
            b = batch(); setattr(b, key, value)
            result = request_rows(Runner(), b)
            self.assertEqual(result['status'], 'OBSERVED')
            self.assertEqual(result['token_row_status'], 'UNKNOWN')
            self.assertIsNone(result['token_row_ranges'])

    def test_prepared_and_sampling_boundaries_survive_state_clear_without_changes(self):
        runner = Runner()
        schedule = types.SimpleNamespace(x=torch.ones(3, 8), num_scheduled_tokens={'b': 2, 'a': 1})
        runner.execute_model(schedule); baseline = runner.sample_tokens().clone()
        rng = torch.get_rng_state().clone()
        observer = ReadonlyObserver(runner.model, runner, rank=0)
        observer.install()
        runner.execute_model(schedule); actual = runner.sample_tokens()
        observer.remove()
        self.assertTrue(torch.equal(actual, baseline))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        events = observer.page(0, 256)['events']
        self.assertEqual(next(e for e in events if e['kind'] == 'prepared_request_rows')['rows']['status'], 'OBSERVED')
        self.assertEqual(next(e for e in events if e['kind'] == 'logits_boundary_result')['rows']['request_ids'], ['b', 'a'])
        self.assertTrue(observer.page()['complete'])
        for name in ('execute_model', 'sample_tokens', 'prepare_inputs'):
            self.assertNotIn(name, vars(runner))
