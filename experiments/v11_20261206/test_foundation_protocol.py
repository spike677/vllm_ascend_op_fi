import concurrent.futures
import types
import unittest

import torch

from fault_injection.b3.capability_inventory import build_inventory
from fault_injection.b3.deployment_bindings import DeploymentBindings
from fault_injection.b3.foundation_protocol import FoundationProtocol, idle_clean
from fault_injection.b3.group import Group
from fault_injection.b3.runtime import Runtime
from test_runtime_candidate import Runner
from test_shared_contracts import groups
from test_contract_runtime import Round


class BatchRunner(Runner):
    def execute_model(self, scheduler):
        ids = list(scheduler.num_scheduled_tokens)
        self.input_batch = types.SimpleNamespace(_req_ids=ids, req_ids=ids,
            req_id_to_index={rid: i for i, rid in enumerate(ids)})
        if not ids:
            return None
        return self.model.compute_logits(self.model(torch.ones((len(ids), 8), dtype=torch.bfloat16)))

    def sample_tokens(self):
        return 'unchanged sampler result'


def make(rank=0, size=1, exchange=None):
    worker = types.SimpleNamespace(rank=rank, model_runner=BatchRunner())
    inventory = build_inventory(worker.model_runner.model, topology=groups(rank, size), environment={'CPU': True, 'launch': {'enforce_eager': True}})
    store = DeploymentBindings({'CPU': True, 'launch': {'enforce_eager': True}}, inventory, 'boot-' + str(rank))
    return Runtime(worker, contract_store=store, group=Group(tuple(range(size)), rank),
                   exchange=exchange or (lambda row: [row]))


class FoundationTests(unittest.TestCase):
    def test_actual_idle_boundaries_record_batch_rows_and_sampler_without_changes(self):
        r = make()
        before = r.model.weight.detach().clone()
        scheduler = types.SimpleNamespace(num_scheduled_tokens={'a': 5, 'b': 2})
        result = r.runner.execute_model(scheduler)
        self.assertEqual(r.runner.sample_tokens(), 'unchanged sampler result')
        self.assertTrue(torch.equal(result, torch.ones((2, 8), dtype=torch.bfloat16)))
        report = r.foundation_protocol.report()
        self.assertEqual([e['kind'] for e in report['events']],
                         ['execute_begin', 'logits_result', 'execute_end', 'sample_begin', 'sample_end'])
        event = report['events'][1]
        self.assertTrue(event['request_row_join'])
        self.assertEqual(event['batch_rows']['request_to_row'], {'a': 0, 'b': 1})
        self.assertTrue(torch.equal(before, r.model.weight))
        self.assertFalse(report['contract_binding_granted'])
        self.assertFalse(r.contract_store.foundation()['injection_allowed'])

    def test_empty_housekeeping_has_no_extra_collective_or_observed_hit(self):
        r = make()
        r.exchange = lambda row: self.fail('empty step must not collect metadata')
        self.assertIsNone(r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={})))
        self.assertEqual(r.foundation_protocol.report()['events'], [])

    def test_idle_clean_uses_standard_fence_and_does_not_claim_mutation_recovery(self):
        r = make()
        calls = []
        r.fence = lambda: calls.append('fence')
        result = idle_clean(r, {'round_id': 'a' * 32})
        self.assertEqual(calls, ['fence', 'fence'])
        self.assertTrue(result['standard_clean']['restored'])
        self.assertFalse(result['mutation_recovery_tested'])
        self.assertEqual(r.foundation_protocol.report()['events'][0]['kind'], 'idle_clean')

    def test_one_rank_has_owner_all_refuse_without_touching_owner(self):
        exchange = Round(4)
        runtimes = [make(i, 4, exchange.exchange) for i in range(4)]
        runtimes[2].owner = 'foreign'
        runtimes[2].recipe = {'kind': 'weight'}
        def call(r):
            try:
                return idle_clean(r, {'round_id': 'b' * 32})
            except ValueError as error:
                return str(error)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(call, runtimes))
        self.assertEqual(results, ['FOUNDATION_IDLE_CLEAN_ALL_RANK_REFUSED'] * 4)
        self.assertEqual(runtimes[2].owner, 'foreign')

    def test_bounded_metadata_truncates_evidence_without_interrupting_inference(self):
        r = make()
        r.foundation_protocol.limit = 2
        result = r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a': 1}))
        self.assertEqual(result.shape, (1, 8))
        report = r.foundation_protocol.report()
        self.assertFalse(report['complete'])
        self.assertEqual(report['dropped'], 1)
        self.assertFalse(report['contract_binding_granted'])

    def test_foreign_replacement_invalidates_observation(self):
        r = make()
        r.runner.execute_model = lambda scheduler: None
        with self.assertRaisesRegex(ValueError, 'BINDING_CHANGED'):
            r.foundation_protocol.report()

    def test_legacy_runtime_does_not_collect_foundation_evidence(self):
        worker = types.SimpleNamespace(rank=0, model_runner=BatchRunner())
        r = Runtime(worker, group=Group((0,), 0), exchange=lambda row: [row])
        self.assertIsNone(r.foundation_protocol)
        self.assertEqual(r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a': 1})).shape, (1, 8))


if __name__ == '__main__':
    unittest.main()
