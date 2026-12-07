"""Shared admission exercised through the actual Runtime before writes."""
import concurrent.futures
import copy
import threading
import types
import unittest
from unittest.mock import patch

from fault_injection.b3.runtime import Runtime
from fault_injection.b3.group import Group
from fault_injection.b3.recipes import recipe
from fault_injection.b3.capability_inventory import build_inventory
from fault_injection.b3.deployment_bindings import DeploymentBindings
from fault_injection.b3.entry_contract_catalog import REGISTRY
from test_shared_contracts import groups, pass_contract
from test_runtime_candidate import Runner


NAME = 'b3.row18.norm_output'


class Round:
    def __init__(self, size):
        self.size = size
        self.condition = threading.Condition()
        self.rows = {}
        self.barrier = threading.Barrier(size, timeout=3)

    def exchange(self, row):
        with self.condition:
            self.rows[row['rank']] = copy.deepcopy(row)
        self.barrier.wait()
        with self.condition:
            result = copy.deepcopy(list(self.rows.values()))
        leader = self.barrier.wait()
        if leader == 0:
            with self.condition:self.rows.clear()
        self.barrier.wait()
        return result


class ControlRunner(Runner):
    def sample_tokens(self):
        return None


def ready_store(worker, size):
    env = {'cpu_only': True, 'launch': {'enforce_eager': True}}
    inventory = build_inventory(worker.model_runner.model, topology=groups(worker.rank, size), environment=env)
    d = DeploymentBindings(env, inventory, 'boot-' + str(worker.rank))
    for cid in REGISTRY['foundation'] + ['C01', 'C02']:
        pass_contract(d, cid)
    d.record_role('decoder.input_and_post_attention_norm', sites=['CPU-only'], proof_sha256=['a' * 64])
    d.select_branch(NAME, 'observed_consumer_only', [], ['b' * 64])
    return d


def runtimes(size):
    round_ = Round(size)
    result = []
    for rank in range(size):
        worker = types.SimpleNamespace(rank=rank, model_runner=ControlRunner())
        store = ready_store(worker, size)
        result.append(Runtime(worker, group=Group(tuple(range(size)), rank), exchange=round_.exchange,
                              contract_store=store))
        # This test isolates admission policy with synthetic contract records.
        # Live callable references are still mandatory; module-contract tests
        # separately exercise their creation from real CPU model execution.
        from fault_injection.b3.module_contracts import function_identity
        monitor=result[-1].module_contracts
        for site,module in result[-1].target_cache[NAME]:
            refs,sources=function_identity(module)
            monitor.bound_refs.extend(refs);monitor.bound_sources[site]=sources
    return result


def run_all(rows, *, contracts=None, name=NAME):
    control = dict(call_id='a' * 32, mode='daily', recipe_sha256=recipe(NAME)[1],
                   members=list(range(len(rows))), boot_ids={str(r.rank): r.boot_id for r in rows})
    def run(r):
        try:
            return r.enable(name, 'owner', 1, control_contract=control if contracts is None else contracts(r, control))
        except Exception as error:
            return error
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(rows)) as pool:
        return list(pool.map(run, rows))


class ContractRuntimeTests(unittest.TestCase):
    def test_malformed_name_also_participates_in_refusal_round(self):
        rows=runtimes(2)
        result=run_all(rows,name={'invalid':'json value'})
        self.assertTrue(all(isinstance(r,ValueError) and 'SHARED_CONTRACT_NOT_READY' in str(r) for r in result))
        self.assertTrue(all(r.owner is None for r in rows))

    def test_actual_runtime_accepts_non_kv_without_c20_on_tp1_tp4_tp8(self):
        for size in (1, 4, 8):
            with self.subTest(size=size):
                rows = runtimes(size)
                result = run_all(rows)
                self.assertFalse(any(isinstance(r, Exception) for r in result), result)
                for r in rows:
                    self.assertEqual(r.owner, 'owner')
                    self.assertTrue(r.clean('owner', 1)['restored'])
                    self.assertIsNone(r.audit()['owner'])

    def test_single_rank_unproven_foundation_refuses_all_before_owner_or_writes(self):
        rows = runtimes(4)
        rows[2].contract_store.observe_failure('C38', 'RECOVERY_UNPROVEN')
        snapshots = [r.model.weight.detach().clone() for r in rows]
        result = run_all(rows)
        self.assertTrue(all(isinstance(r, ValueError) and 'SHARED_CONTRACT_NOT_READY' in str(r) for r in result))
        for r, expected in zip(rows, snapshots):
            self.assertIsNone(r.owner)
            self.assertEqual(r.generation, 0)
            self.assertTrue(r.model.weight.equal(expected))
            self.assertEqual(r.snapshots, [])

    def test_one_rank_bad_boot_participates_in_refusal_without_stranding_peer(self):
        rows = runtimes(2)
        def altered(r, control):
            value = copy.deepcopy(control)
            if r.rank == 1:
                value['boot_ids']['1'] = 'stale'
            return value
        result = run_all(rows, contracts=altered)
        self.assertTrue(all(isinstance(r, ValueError) and 'BOOT_CHANGED' in str(r) for r in result))
        self.assertTrue(all(r.owner is None for r in rows))

    def test_missing_rank_and_changed_owned_binding_never_write(self):
        rows = runtimes(2)
        rows[0].exchange = lambda row: [row]
        with self.assertRaisesRegex(ValueError, 'RANK_REPLY'):
            rows[0].enable(NAME, 'owner', 1, control_contract={})
        self.assertIsNone(rows[0].owner)
        rows = runtimes(2)
        rows[1].model.compute_logits = lambda x: x
        result = run_all(rows)
        self.assertTrue(all(isinstance(r, ValueError) and 'BINDING_CHANGED' in str(r) for r in result))
        self.assertTrue(all(r.owner is None for r in rows))

    def test_catalogue_cannot_bypass_shared_foundation(self):
        rows = runtimes(1)
        rows[0].contract_store.observe_failure('C36', 'FRAME_NOT_OBSERVED')
        entry = rows[0].bootstrap()['recipes'][NAME]
        self.assertFalse(entry['supported'])
        self.assertFalse(entry['environment']['allowed'])
        self.assertEqual(entry['shared_contracts']['state'], 'unknown')

    def test_new_entry_requires_authority_and_store_even_if_runtime_already_cached(self):
        from demoncat.runtime.vllm_ascend.worker_extension.v11_contract_extension import V11ContractExtension
        worker = V11ContractExtension()
        worker._b3_candidate = types.SimpleNamespace(contract_store=None)
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'STARTUP_AUTHORITY'):
                worker._b3_runtime()
        with patch.dict('os.environ', {'DCAT_V11_CONTRACT_AUTHORITY': 'dedicated-contract-candidate',
                                      'DCAT_B3_AUTHORITY': 'dedicated-candidate'}):
            with self.assertRaisesRegex(ValueError, 'STORE_REQUIRED'):
                worker._b3_runtime()


if __name__ == '__main__':
    unittest.main()
