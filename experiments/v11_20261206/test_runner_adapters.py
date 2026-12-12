import ast
import concurrent.futures
import copy
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch

from fault_injection.b3.runtime import Runtime
from fault_injection.b3.group import Group
from fault_injection.b3.runner_adapters import select_adapter
from fault_injection.b3.source_contracts import check_source_contract
from fault_injection.b3.capability_inventory import build_inventory
from fault_injection.b3.deployment_bindings import DeploymentBindings
from fault_injection.b3.foundation_protocol import idle_clean
from fault_injection.b3.foundation_binding import frame_proof
from test_runtime_candidate import Runner
from test_foundation_protocol import BatchRunner
from test_contract_runtime import Round
from test_shared_contracts import groups
from build_runner_contracts import SPECS
from v1_control_reference import bind_reference


class PreparedRunner(Runner):
    def __init__(self):
        super().__init__()
        del self.input_batch
        self.req_states = types.SimpleNamespace(req_id_to_index={})
        self.execute_model_state = None
        self.break_rows = False
        self.extra_logits = False
        self.pad = 0
        self.model_calls = 0
        self.slot_offset = 5
        self.model.config = types.SimpleNamespace(vocab_size=8)

    def prepare_inputs(self, scheduler):
        ids = list(reversed(list(scheduler.num_scheduled_tokens)))
        counts = [scheduler.num_scheduled_tokens[rid] for rid in ids]
        slots = np.arange(len(ids), dtype=np.int64) + self.slot_offset
        self.req_states.req_id_to_index = dict(zip(ids, map(int, slots)))
        if self.break_rows:
            self.req_states.req_id_to_index[ids[0]] += 1
        return types.SimpleNamespace(req_ids=ids, num_reqs=len(ids), idx_mapping_np=slots,
            num_scheduled_tokens=np.array(counts, dtype=np.int64),
            query_start_loc_np=np.array([0]+list(np.cumsum(counts)), dtype=np.int64),
            num_tokens=sum(counts), num_draft_tokens=0, logits_indices=torch.arange(len(ids)))

    def execute_model(self, scheduler):
        if not scheduler.num_scheduled_tokens:
            return None
        batch = self.prepare_inputs(scheduler)
        self.model_calls += 1
        hidden = self.model(torch.ones((batch.num_reqs, 8), dtype=torch.bfloat16))
        self.execute_model_state = types.SimpleNamespace(input_batch=batch, hidden_states=hidden)
        return None

    def sample(self, hidden_states, input_batch, grammar_output=None):
        if self.pad:
            hidden_states = torch.cat([hidden_states, hidden_states[:1].expand(self.pad, -1)])
        logits = self.model.compute_logits(hidden_states)
        return logits[:input_batch.num_reqs] * 1

    def sample_tokens(self):
        state = self.execute_model_state
        if state is None:
            return None
        self.execute_model_state = None
        result = self.sample(state.hidden_states, state.input_batch)
        if self.extra_logits:
            self.model.compute_logits(torch.zeros((7, 8), dtype=torch.bfloat16))
        return result


def make(runner=None, rank=0, size=1, exchange=None, foundation=False, mode="acceptance"):
    worker = types.SimpleNamespace(rank=rank, model_runner=runner or PreparedRunner())
    store = None
    if foundation:
        env = {'CPU': True, 'launch': {'enforce_eager': True}}
        inventory = build_inventory(worker.model_runner.model, topology=groups(rank, size), environment=env)
        store = DeploymentBindings(env, inventory, 'boot-'+str(rank))
    return Runtime(worker, group=Group(tuple(range(size)), rank),
                   exchange=exchange or (lambda row: [row]), contract_store=store,mode=mode)


def outcome(fn):
    try:
        fn()
        return 'OK'
    except Exception as error:
        return type(error).__name__+':'+str(error)


class RunnerAdapterTests(unittest.TestCase):
    def test_v1_control_ast_identical_after_identity_adapter_substitution(self):
        root = Path(__file__).resolve().parents[2]
        old = ast.parse((Path(__file__).parent/'v1_control_reference.py').read_bytes()).body[-1]
        new = ast.parse((root/'fault_injection/b3/runner_control_strict.py').read_bytes()).body[-1]
        class Identity(ast.NodeTransformer):
            def visit_Call(self, node):
                node = self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'adapter':
                    if node.func.attr in ('execute', 'sample', 'observed_logits', 'logits'):
                        return node.args[0]
                    if node.func.attr == 'logits_ids':
                        return ast.parse("list(getattr(getattr(self.runner,'input_batch',None),'req_ids',[]))", mode='eval').body
                return node
            def visit_Assign(self, node):
                if any(isinstance(x, ast.Name) and x.id == 'evidence_out' for x in node.targets):
                    return None
                return self.generic_visit(node)
            def visit_Name(self, node):
                if node.id == 'evidence_out':
                    node.id = 'out'
                return node
        # Compare the active path with v1, after checking and removing only
        # the explicit idle dispatch. test_idle_control exercises both branches.
        class ActiveOnly(ast.NodeTransformer):
            def visit_If(self, node):
                if ast.unparse(node.test) in ('passthrough(self)', 'idle(self)'):
                    assert len(node.body) == 1 and isinstance(node.body[0], ast.Return) and not node.orelse
                    return None
                return self.generic_visit(node)

            def visit_FunctionDef(self, node):
                if node.name in ('dispatch_sample', 'dispatch_logits'):
                    key = node.name.split('_')[1]
                    assert ast.unparse(node.body[0]) == f'call = {key}_original if passthrough(self) else checked_{key}'
                    assert len(node.body) == 2 and ast.unparse(node.body[1]) == 'return call(*args, **kwargs)'
                    return None
                return self.generic_visit(node)

            def visit_Assign(self, node):
                key = ast.unparse(node.targets[0])
                if key in ('raw_execute', 'checked_logits', 'checked_sample'):
                    assert ast.unparse(node.value) == dict(raw_execute='self.runner.execute_model',
                        checked_logits='adapter.logits(logits, logits_original)', checked_sample='adapter.sample(sample)')[key]
                    return None
                return self.generic_visit(node)

            def visit_Name(self, node):
                if node.id in ('dispatch_sample', 'dispatch_logits', 'raw_execute'):
                    return ast.parse(dict(dispatch_sample='sample',dispatch_logits='logits',
                        raw_execute='self.runner.execute_model')[node.id],mode='eval').body
                return node
        new = Identity().visit(ActiveOnly().visit(copy.deepcopy(new)))
        new.name = old.name
        new.args = copy.deepcopy(old.args)
        self.assertEqual(ast.dump(new), ast.dump(old))

    def test_v1_full_cycle_matches_reference_control_body(self):
        scheduler = types.SimpleNamespace(num_scheduled_tokens={'a': 2, 'b': 1})
        runs = []
        for reference in (True, False):
            with patch.object(Runtime, '_pin_control_boundaries', bind_reference) if reference else _nothing():
                r = make(BatchRunner())
            baseline = r.runner.execute_model(scheduler).clone()
            r.enable('b3.row18.norm_output', 'owner', 1)
            fault = r.runner.execute_model(scheduler).clone()
            counts = r.counts.clone()
            r.clean('owner', 1)
            restored = r.runner.execute_model(scheduler).clone()
            runs.append((baseline, fault, counts, restored, r.audit()))
        for a, b in zip(runs[0][:-1], runs[1][:-1]):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
        self.assertEqual(runs[0][-1], runs[1][-1])

    def test_prepared_rows_survive_cleared_state_and_extra_prompt_logprobs(self):
        r = make(foundation=True)
        r.runner.extra_logits = True
        r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a': 3, 'b': 1}))
        result = r.runner.sample_tokens()
        self.assertIsNone(r.runner.execute_model_state)
        self.assertEqual(result.shape, (2, 8))
        self.assertEqual(list(r.logits), ['b', 'a'])
        self.assertEqual([len(v) for v in r.logits.values()], [1, 1])
        self.assertTrue(all(v[0]['request_row_join'] for v in r.logits.values()))
        idle_clean(r, {'round_id': 'a'*32})
        proof = frame_proof(r.foundation_protocol.report())
        self.assertEqual(len(proof['frames']), 1)

    def test_padding_rows_are_excluded_from_baseline_evidence(self):
        r = make(foundation=True); r.runner.pad = 3
        r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a': 1, 'b': 1}))
        self.assertEqual(r.runner.sample_tokens().shape, (2, 8))
        logits = next(e for e in r.foundation_protocol.report()['events'] if e['kind'] == 'logits_result')
        self.assertEqual(logits['result']['shape'], [2, 8])
        self.assertTrue(logits['request_row_join'])

    def test_empty_housekeeping_adds_no_collective(self):
        r = make(foundation=True)
        r.exchange = lambda row: self.fail('unexpected collective')
        self.assertIsNone(r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={})))
        self.assertIsNone(r.runner.sample_tokens())
        self.assertEqual(r.foundation_protocol.events, [])

    def test_clean_cannot_claim_recovery_while_sample_pending(self):
        r = make()
        r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a': 1}))
        with self.assertRaisesRegex(ValueError, 'NOT_DRAINED'):
            r.clean(None, 0)
        r.runner.sample_tokens()
        self.assertTrue(r.clean(None, 0)['restored'])

    def test_one_rank_wrong_rows_both_refuse_before_model(self):
        exchange = Round(2)
        rs = [make(rank=i, size=2, exchange=exchange.exchange) for i in range(2)]
        for r in rs: r.enable('b3.row18.norm_output', 'owner', 1)
        rs[1].runner.break_rows = True
        def run(r):
            return outcome(lambda: r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a': 1})))
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(run, rs))
        self.assertEqual(results[0], results[1])
        self.assertIn('ALL_RANK_REFUSED', results[0])
        self.assertTrue(all(r.runner.model_calls == 0 and r.quarantined for r in rs))

    def test_rank_local_slots_may_differ_but_logical_rows_agree(self):
        exchange = Round(2)
        rs = [make(rank=i, size=2, exchange=exchange.exchange) for i in range(2)]
        for r in rs: r.enable('b3.row18.norm_output', 'owner', 1)
        rs[1].runner.slot_offset = 50
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda r: r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a': 1})), rs))
            results = list(pool.map(lambda r: r.runner.sample_tokens(), rs))
        self.assertTrue(torch.equal(results[0], results[1]))
        self.assertTrue(all(not r.quarantined for r in rs))

    def test_declared_function_code_change_after_binding_is_rejected(self):
        r = make()
        fn = PreparedRunner.sample
        original = fn.__code__
        try:
            fn.__code__ = (lambda self, *args, **kwargs: None).__code__
            with self.assertRaisesRegex(ValueError, 'FUNCTION_CHANGED'):
                r._identity_current()
        finally:
            fn.__code__ = original
        r._identity_current()

    def test_sample_frame_mismatch_all_ranks_refuse(self):
        exchange = Round(2)
        rs = [make(rank=i, size=2, exchange=exchange.exchange) for i in range(2)]
        for r in rs: r.enable('b3.row18.norm_output', 'owner', 1)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda r: r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a': 1})), rs))
            rs[1].runner.execute_model_state.input_batch = None
            results = list(pool.map(lambda r: outcome(r.runner.sample_tokens), rs))
        self.assertEqual(results[0], results[1])
        self.assertIn('SAMPLE_FRAME_MISMATCH', results[0])

    def test_missing_rank_never_accepts(self):
        r = make(size=2)
        r.enable('b3.row18.norm_output', 'owner', 1)
        with self.assertRaises(ValueError):
            r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a': 1}))
        self.assertTrue(r.quarantined)
        self.assertEqual(r.runner.model_calls, 0)

    def test_interface_ambiguity_and_unreviewed_npu_source_refused(self):
        runner = PreparedRunner(); runner.input_batch = types.SimpleNamespace()
        with self.assertRaisesRegex(ValueError, 'AMBIGUOUS'):
            select_adapter(types.SimpleNamespace(runner=runner, model_device=types.SimpleNamespace(type='npu')))
        del runner.input_batch
        with self.assertRaisesRegex(ValueError, 'SOURCE_CONTRACT_UNPROVEN'):
            select_adapter(types.SimpleNamespace(runner=runner, model_device=types.SimpleNamespace(type='npu')))

    def test_generated_sources_reject_signature_function_and_closure_changes(self):
        from fault_injection.b3.reviewed_runner_contracts import CONTRACTS
        for key, path, sha, entries in SPECS:
            self.assertTrue(check_source_contract(path, CONTRACTS[key])['admissible'])
            if key in ('runtime_guard_wrappers','eplb_wrapper'):
                continue
            tree = ast.parse(path.read_bytes())
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == entries[0].split('.')[0])
            for mutation in ('signature', 'function', 'closure'):
                changed = copy.deepcopy(tree)
                target = next(n for n in changed.body if isinstance(n, ast.ClassDef) and n.name == cls.name)
                fn = next(n for n in target.body if isinstance(n, ast.FunctionDef) and n.name == 'execute_model')
                if mutation == 'signature':fn.args.kwonlyargs.append(ast.arg(arg='changed'));fn.args.kw_defaults.append(ast.Constant(None))
                elif mutation == 'function':fn.body.append(ast.Raise(exc=ast.Call(func=ast.Name(id='ValueError',ctx=ast.Load()),args=[],keywords=[])))
                else:target.body.append(ast.parse('def changed_helper(self): return 1').body[0])
                with tempfile.TemporaryDirectory() as tmp:
                    candidate = Path(tmp)/'runner.py';candidate.write_text(ast.unparse(ast.fix_missing_locations(changed)), encoding='utf-8')
                    self.assertFalse(check_source_contract(candidate, CONTRACTS[key])['admissible'], (key,mutation))

    def test_live_decorator_closure_and_function_code_are_checked(self):
        from fault_injection.b3.runner_source_contracts import verified_chain
        from fault_injection.b3.source_contracts import describe_source
        import importlib.util
        raw=b'import torch\nclass Example:\n @torch.inference_mode()\n def execute_model(self, x): return x + 1\n'
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fixture.py';path.write_bytes(raw)
            spec=importlib.util.spec_from_file_location('runner_chain_fixture',path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            contracts=[dict(id='cpu-fixture-only',description=describe_source(raw,['Example.execute_model']))]
            fn=module.Example.execute_model
            self.assertEqual(len(verified_chain(fn,contracts)),2)
            cell=next(c for c in fn.__closure__ if c.cell_contents is fn.__wrapped__)
            original=cell.cell_contents;cell.cell_contents=lambda *a:None
            with self.assertRaisesRegex(ValueError,'CLOSURE_MISMATCH'):verified_chain(fn,contracts)
            cell.cell_contents=original
            old_code=original.__code__;original.__code__=(lambda self,x:x-1).__code__
            with self.assertRaisesRegex(ValueError,'SOURCE_CONTRACT_UNPROVEN'):verified_chain(fn,contracts)
            original.__code__=old_code


from contextlib import nullcontext as _nothing

if __name__ == '__main__':
    unittest.main()
