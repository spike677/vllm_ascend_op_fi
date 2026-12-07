import copy
import hashlib
import json
import types
import unittest

import torch
from fault_injection.b3.capability_inventory import build_inventory, fact, prerequisite_checks
from fault_injection.b3.deployment_bindings import DeploymentBindings, combine_reports
from fault_injection.b3.entry_contract_catalog import REGISTRY
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.recipes import RECIPES


class Model(torch.nn.Module):
    def __init__(self, visual=False, hidden=5120):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=hidden, kv_lora_rank=0,
            n_routed_experts=0, num_experts=0, vision_config=types.SimpleNamespace() if visual else None)
        self.unrelated_name = torch.nn.Conv3d(3, 8, (2, 16, 16)) if visual else torch.nn.Linear(8, 8)

    @property
    def visual(self):
        raise AssertionError('an attribute name is not a role')

    @property
    def quant_method(self):
        raise AssertionError('do not execute getters')

    def forward(self, x):
        return self.unrelated_name(x)


def groups(rank=0, size=2):
    return {k: fact(dict(members=list(range(size)) if k == 'tp' else [rank],
               rank=rank, local_rank=rank if k == 'tp' else 0, source='runtime_group'), ['runtime'])
            for k in ('tp', 'ep', 'pcp', 'dcp', 'pp')}


def deployment():
    inventory = build_inventory(Model(), topology=groups(), environment={'image': 'test', 'product': 'v2', 'launch': {'enforce_eager': True}})
    return DeploymentBindings({'image': 'test', 'product': 'v2', 'launch': {'enforce_eager': True}}, inventory, 'boot-1')


def pass_contract(d, cid):
    return d.record(cid, dict(status='PASS', layer=REGISTRY['contracts'][cid]['fixed_layer'],
        deployment_sha256=d.identity, boot_id=d.boot_id, inventory_sha256=d.inventory['sha256'],
        source_identity_sha256='a' * 64, sites=[dict(site_id='site1', evidence_sha256=['b' * 64])],
        proofs={k: ['c' * 64] for k in ('inputs', 'outputs', 'consumer', 'recovery_boundary', 'invalidation')}))


class InventoryTests(unittest.TestCase):
    def test_gdn_geometry_and_nested_vocabulary_shard_are_observed_without_paths(self):
        model=Model()
        model.config.layer_types=['linear_attention']
        model.unrelated_name.num_k_heads=16;model.unrelated_name.num_v_heads=32
        model.unrelated_name.head_k_dim=128;model.unrelated_name.head_v_dim=128
        model.unrelated_name.shard_indices=types.SimpleNamespace(org_vocab_start_index=100,org_vocab_end_index=200)
        result=build_inventory(model)
        self.assertTrue(result['features']['gdn']['value'])
        self.assertEqual(result['features']['vocabulary_parallel']['value'][0]['shard']['org_vocab_start_index'],100)

    def test_runtime_config_is_fallback_not_model_name_and_input_groups_unchanged(self):
        model = Model()
        config = model.config
        del model.config
        topology = groups()
        topology['tp']['value']['rank'] = 99
        original = copy.deepcopy(topology)
        inventory = build_inventory(model, topology=topology, runtime_config=config)
        self.assertEqual(inventory['config_source'], 'runner.vllm_config.model_config.hf_config')
        self.assertEqual(inventory['features']['key_widths']['value']['hidden_size'], 5120)
        self.assertEqual(topology, original)

    def test_renamed_visual_module_found_without_visual_attribute(self):
        model = Model(visual=True)
        before = model.unrelated_name.weight.detach().clone()
        result = build_inventory(model, topology=groups())
        self.assertTrue(result['features']['vision_conv3d']['value'])
        self.assertTrue(result['features']['vision_tower']['value'])
        self.assertTrue(torch.equal(before, model.unrelated_name.weight))
        self.assertFalse(model._forward_hooks)
        self.assertFalse(result['actual_forward_observed'])
        model.add_module('renamed_again', model.unrelated_name)
        del model.unrelated_name
        second = build_inventory(model, topology=groups())
        self.assertTrue(second['features']['vision_conv3d']['value'])

    def test_missing_topology_never_inferred_singleton(self):
        result = build_inventory(Model())
        self.assertEqual({v['status'] for v in result['topology'].values()}, {'unknown'})
        broken = groups(); broken['tp']['value']['rank'] = 22
        result = build_inventory(Model(), topology=broken)
        self.assertEqual(result['topology']['tp']['status'], 'unknown')

    def test_model_name_and_int8_weight_cannot_prove_w8a8(self):
        model = Model()
        model.config.model_type = 'Qwen3.8-W8A8'
        model.unrelated_name.weight = torch.nn.Parameter(torch.ones((8, 8), dtype=torch.int8), requires_grad=False)
        inventory = build_inventory(model)
        self.assertEqual(inventory['features']['w8a8']['status'], 'unknown')
        self.assertEqual(inventory['features']['storage_layouts']['status'], 'unknown')

    def test_model_prerequisite_failure_comes_from_inventory(self):
        inventory = build_inventory(Model(hidden=4096))
        checks = prerequisite_checks(RECIPES['b3.row26.attention_destination'], inventory)
        self.assertEqual(checks[0]['status'], 'FAIL')
        self.assertEqual(checks[0]['evidence']['inventory_sha256'], inventory['sha256'])
        visual = prerequisite_checks(RECIPES['b3.row17.spatial_padding'], inventory)
        self.assertEqual(visual[0]['reason'], 'MODEL_PREREQUISITE_ABSENT:vision_conv3d')
        inventory['features']['vision_conv3d']['value'] = True
        with self.assertRaisesRegex(ValueError, 'INVENTORY_SHA'):
            prerequisite_checks(RECIPES['b3.row17.spatial_padding'], inventory)

    def test_mla_requires_config_and_actual_geometry(self):
        model = Model(); model.config.kv_lora_rank = 512
        self.assertEqual(build_inventory(model)['features']['mla']['status'], 'unknown')
        model.unrelated_name.kv_lora_rank = 512
        model.unrelated_name.qk_rope_head_dim = 64
        self.assertTrue(build_inventory(model)['features']['mla']['value'])


class SharedContractsTests(unittest.TestCase):
    def test_real_group_control_round_is_distinct_from_other_contracts(self):
        d=deployment();rows=[];nonce='a'*32
        for rank in (0,1):
            topology=groups(rank=rank)
            topology['tp']['evidence']=dict(process_group_checked=True,source={'admissible':True})
            row=dict(rank=rank,members=[0,1],environment_sha256='a'*64,read_only=True,
                     model_capabilities={'topology':topology},control_round=nonce,deployment=d.report(RECIPES))
            row['sha256']=fingerprint(row);rows.append(row)
        result=combine_reports(rows,[0,1],control_round=nonce)
        self.assertEqual(result['bound_contracts'],0)
        self.assertEqual(result['group_contract_bindings']['C23']['status'],'UNKNOWN')
        self.assertEqual(result['group_contract_bindings']['C23']['observation_status'],'OBSERVED')
        self.assertFalse(result['injection_allowed'])
        self.assertEqual(result['name_states']['unknown'],60)
        self.assertEqual(result['name_states']['unavailable'],5)  # no visual tower in fixture
        self.assertEqual(combine_reports(rows,[0,1])['bound_contracts'],0)
        self.assertEqual(combine_reports(rows,[0,1],control_round='b'*32)['reason'],'CONTRACT_SURVEY_CONTROL_ROUND_DIVERGED')
        rows[1]['model_capabilities']['topology']['tp']['value']['local_rank']=0
        rows[1]['sha256']=fingerprint({k:v for k,v in rows[1].items() if k!='sha256'})
        self.assertEqual(combine_reports(rows,[0,1],control_round=nonce)['bound_contracts'],0)
    def test_inventory_cannot_be_rebound_to_another_environment_or_role(self):
        d=deployment()
        with self.assertRaisesRegex(ValueError,'INVENTORY_ENVIRONMENT_CHANGED'):
            DeploymentBindings({'image':'other'},d.inventory,'new-boot')
        with self.assertRaisesRegex(ValueError,'ROLE_NOT_DECLARED'):
            d.record_role('random.tensor',sites=['address'],proof_sha256=['a'*64])
        with self.assertRaisesRegex(ValueError,'VALIDATION_RECIPE_NOT_DECLARED'):
            d.record_validation('not-a-recipe',{})
    def test_approved_65_names_67_recipes_38_contracts(self):
        self.assertEqual(len(REGISTRY['contracts']), 38)
        self.assertEqual(len(REGISTRY['recipes']), 67)
        self.assertEqual(len({r['public_name'] for r in REGISTRY['recipes'].values()}), 65)
        self.assertEqual(len(REGISTRY['contracts']['C20']['dependent_public_names']), 17)
        for name, definition in RECIPES.items():
            self.assertEqual(hashlib.sha256(json.dumps(definition, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                             REGISTRY['recipes'][name]['definition_identity'])

    def test_one_contract_one_binding_and_layer_never_changes(self):
        d = deployment(); first = pass_contract(d, 'C01'); second = pass_contract(d, 'C01')
        self.assertEqual(len(d.bindings), 38)
        self.assertEqual(first['binding_sha256'], second['binding_sha256'])
        first['layer'] = 'native'
        with self.assertRaisesRegex(ValueError, 'CROSS_LAYER'):
            d.record('C01', first)

    def test_boot_environment_and_inventory_invalidate(self):
        d = deployment(); record = pass_contract(d, 'C01')
        for field in ('boot_id', 'inventory_sha256', 'deployment_sha256'):
            wrong = dict(record, **{field: 'changed'})
            with self.assertRaisesRegex(ValueError, 'STALE_DEPLOYMENT'):
                d.record('C01', wrong)

    def test_name_and_schema_hint_without_producer_consumer_proof_rejected(self):
        d = deployment(); record = pass_contract(d, 'C05')
        record['proofs']['consumer'] = []
        record['operator_name'] = 'npu_quant_matmul'
        with self.assertRaisesRegex(ValueError, 'PROOF_INCOMPLETE'):
            d.record('C05', record)

    def test_foundation_failure_blocks_all_names_including_non_kv(self):
        d = deployment()
        d.observe_failure('C23', 'ALL_RANK_METADATA_FAILED', failed=True)
        report = d.report(RECIPES)
        self.assertEqual(report['name_states']['unavailable'], 65)
        self.assertFalse(any(v['allowed'] for v in report['public_names'].values()))
        self.assertEqual(report['bound_contracts'], 0)

    def test_c01_c02_cannot_unlock_names_without_other_evidence(self):
        d = deployment()
        for c in REGISTRY['foundation'] + ['C01', 'C02']:
            pass_contract(d, c)
        report = d.report(RECIPES)
        self.assertEqual(report['name_states']['unknown'], 60)
        self.assertEqual(report['name_states']['unavailable'], 5)
        self.assertFalse(any(v['allowed'] for v in report['public_names'].values()))
        name = 'b3.row18.norm_output'
        d.record_role('decoder.input_and_post_attention_norm', sites=['observed-norm'], proof_sha256=['d' * 64])
        d.select_branch(name, 'observed_consumer_only', [], ['e' * 64])
        state = d.recipe_state(name, RECIPES[name])
        self.assertEqual(state['state'], 'available_unvalidated')
        self.assertFalse(state['qualification_granted'])

    def test_merged_vision_name_requires_all_three_internal_recipes(self):
        d = deployment(); report = d.report(RECIPES)
        self.assertEqual(len(report['public_names']['vision.compute_precision']['recipes']), 3)

    def test_validation_needs_clean_and_cannot_survive_rebinding(self):
        d = deployment(); name = 'b3.row18.norm_output'
        for c in REGISTRY['foundation'] + ['C01', 'C02']:
            pass_contract(d, c)
        d.record_role('decoder.input_and_post_attention_norm', sites=['norm'], proof_sha256=['d' * 64])
        d.select_branch(name, 'observed_consumer_only', [], ['e' * 64])
        receipt = dict(binding_set_sha256=d.binding_set_sha256(), deployment_sha256=d.identity,
                       device_type='npu', baseline=['a' * 64], fault=['b' * 64], consumer=['b' * 64])
        with self.assertRaisesRegex(ValueError, 'COMPLETE_DEPLOYMENT_VALIDATION'):
            d.record_validation(name, receipt)
        receipt.update({k: ['a' * 64] for k in ('clean', 'restored', 'audit_zero', 'negative_controls')})
        d.record_validation(name, receipt)
        self.assertEqual(d.recipe_state(name, RECIPES[name])['state'], 'validated')
        pass_contract(d, 'C01')
        self.assertEqual(d.recipe_state(name, RECIPES[name])['state'], 'available_unvalidated')

    def test_wrong_parameter_identity_does_not_inherit_binding(self):
        d = deployment(); name = 'b3.row18.norm_output'
        with self.assertRaisesRegex(ValueError, 'MATHEMATICS_OR_PARAMETERS_CHANGED'):
            d.recipe_state(name, dict(RECIPES[name], factor=0))

    def test_missing_rank_and_receipt_tampering_fail_group_review(self):
        d = deployment(); rows = []
        for rank in (0, 1):
            row = dict(rank=rank, members=[0, 1], environment_sha256='a' * 64,
                       read_only=True, deployment=d.report(RECIPES))
            row['sha256'] = fingerprint(row); rows.append(row)
        result = combine_reports(rows, [0, 1])
        self.assertEqual(result['status'], 'READONLY_COMPLETE')
        self.assertEqual(result['name_states']['unknown'], 60)
        self.assertEqual(result['name_states']['unavailable'], 5)  # no visual tower in fixture
        self.assertFalse(result['injection_allowed'])
        self.assertEqual(combine_reports(rows[:1], [0, 1])['status'], 'UNKNOWN')
        rows[1]['deployment']['bindings']['C01']['status'] = 'PASS'
        self.assertEqual(combine_reports(rows, [0, 1])['reason'], 'CONTRACT_SURVEY_RECEIPT_INVALID')
