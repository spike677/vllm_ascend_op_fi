import gc
import types
import unittest
import torch
from fault_injection.b3.contract_observer import ReadonlyObserver, request_rows
from fault_injection.b3.contract_survey import inspect_worker
from fault_injection.b3.environment import fingerprint
from test_shared_contracts import Model, groups


class ModelWithLogits(Model):
    def compute_logits(self, hidden):
        return torch.relu(hidden)


class Runner:
    def __init__(self, model):
        self.model = model
        self.input_batch = types.SimpleNamespace(req_ids=['request-1'])

    def execute_model(self, scheduler_output):
        return self.model(scheduler_output.x)

    def sample_tokens(self, hidden):
        return self.model.compute_logits(hidden)


class ObserverTests(unittest.TestCase):
    def test_request_property_is_not_called_and_inverse_mapping_is_required(self):
        class Batch:
            @property
            def req_ids(self):
                raise AssertionError('property must not run')
        batch = Batch(); batch._req_ids = ['a', 'b']; batch.req_id_to_index = {'a': 0, 'b': 1}
        runner = types.SimpleNamespace(input_batch=batch)
        self.assertEqual(request_rows(runner)['status'], 'OBSERVED')
        batch.req_id_to_index = {'a': 1, 'b': 0}
        self.assertEqual(request_rows(runner)['status'], 'UNKNOWN')
        batch._req_ids = ['a', None]
        self.assertEqual(request_rows(runner)['status'], 'UNKNOWN')

    def test_nested_logits_has_boundary_and_sampling_retains_preceding_frame(self):
        model = ModelWithLogits(); runner = Runner(model)
        runner.input_batch.req_id_to_index = {'request-1': 0}
        o = ReadonlyObserver(model, runner, rank=0)
        o.install()
        schedule = types.SimpleNamespace(x=torch.ones(1, 8), num_scheduled_tokens={'request-1': 1})
        runner.sample_tokens(runner.execute_model(schedule)); o.remove()
        records = o.page(0, 256)['events']
        logits = [r for r in records if r['kind'] == 'logits_boundary_result']
        self.assertEqual(len(logits), 1)
        self.assertEqual(logits[0]['rows']['status'], 'OBSERVED')
        sample = next(r for r in records if r['kind'] == 'frame_begin' and r['boundary'] == 'sample_tokens')
        self.assertEqual(sample['preceding_execute_frame'], 1)
        nested = [r for r in records if r['kind'] in ('boundary_begin', 'boundary_end')]
        self.assertEqual([r['boundary'] for r in nested], ['compute_logits', 'compute_logits'])
        self.assertEqual(nested[0]['boundary_call_id'], nested[1]['boundary_call_id'])

    def test_schema_dataflow_capture_does_not_change_outputs_rng_or_methods(self):
        model = ModelWithLogits().eval(); runner = Runner(model)
        schedule = types.SimpleNamespace(x=torch.ones(2, 8), num_scheduled_tokens={'request-1': 2})
        baseline = runner.sample_tokens(runner.execute_model(schedule)).detach().clone()
        rng = torch.get_rng_state().clone()
        o = ReadonlyObserver(model, runner, rank=0)
        o.install()
        output = runner.sample_tokens(runner.execute_model(schedule))
        o.remove()
        self.assertTrue(torch.equal(output, baseline))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertNotIn('execute_model', vars(runner))
        self.assertNotIn('compute_logits', vars(model))
        self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()))
        pages = o.page(0, 256)
        self.assertTrue(pages['complete'])
        ops = [x for x in pages['events'] if x['kind'] == 'operator']
        self.assertTrue(ops)
        self.assertTrue(all('->' in x['schema'] and '::' in x['schema'] for x in ops))
        self.assertTrue(all(x['arguments'] for x in ops))
        starts = [x for x in pages['events'] if x['kind'] == 'frame_begin']
        self.assertEqual(starts[0]['scheduler_notices'], [{'request-1': 2}])
        self.assertEqual(starts[1]['request_ids'], ['request-1'])
        self.assertNotIn('data_ptr', str(pages))

    def test_budget_failure_preserves_business_and_cannot_be_evidence(self):
        model = ModelWithLogits(); runner = Runner(model)
        schedule = types.SimpleNamespace(x=torch.ones(2, 8), num_scheduled_tokens={'request-1': 2})
        baseline = runner.execute_model(schedule)
        o = ReadonlyObserver(model, runner, rank=0, max_events=1)
        o.install(); result = runner.execute_model(schedule); o.remove()
        self.assertTrue(torch.equal(result, baseline))
        self.assertTrue(o.page()['truncated'])
        self.assertFalse(o.page()['complete'])

    def test_foreign_binding_preserved_own_hooks_removed(self):
        model = ModelWithLogits(); runner = Runner(model)
        o = ReadonlyObserver(model, runner, rank=0)
        o.install(); foreign = lambda *a: None; runner.execute_model = foreign
        with self.assertRaisesRegex(ValueError, 'OWNER_CHANGED'):
            o.remove()
        self.assertIs(runner.execute_model, foreign)
        self.assertNotIn('compute_logits', vars(model))
        self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()))
        self.assertFalse(o.page()['complete'])

    def test_storage_alias_has_shared_token_but_no_strong_device_reference(self):
        model = ModelWithLogits(); o = ReadonlyObserver(model, Runner(model), rank=0)
        t = torch.ones(4); alias = t.view(2, 2)
        a = o.values(t)[0]; b = o.values(alias)[0]
        self.assertEqual(a['storage_id'], b['storage_id'])
        allocation = (str(t.device), t.untyped_storage()._cdata)
        del alias, t; gc.collect()
        self.assertTrue(all(ref() is None for ref in o.storage_tokens[allocation]['tensors']))

    def test_tp8_readonly_census_does_not_call_runtime_or_infer_global_failure_from_c20(self):
        model = ModelWithLogits(); runner = Runner(model)
        worker = types.SimpleNamespace(model_runner=runner, rank=0)
        from unittest.mock import patch
        with patch('fault_injection.b3.runtime.Runtime.__init__', side_effect=AssertionError('old Runtime called')):
            report = inspect_worker(worker, topology=groups(size=8), environment={'image': 'cpu-simulation'}, boot_id='test')
        self.assertEqual(report['deployment']['name_states']['unknown'], 60)
        self.assertEqual(report['deployment']['name_states']['unavailable'], 5)  # no visual tower in fixture
        self.assertNotIn('C20', report['deployment']['foundation']['blocking_contracts'])
        self.assertEqual(report['deployment']['total_contracts'], 38)
        self.assertFalse(report['injection_allowed'])
        self.assertFalse(report['fault_binding_installed'])
        self.assertEqual(report['sha256'], fingerprint({k: v for k, v in report.items() if k != 'sha256'}))
