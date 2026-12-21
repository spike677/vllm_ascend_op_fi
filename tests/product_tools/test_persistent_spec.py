"""Offline checks for the two declared joint persistent scopes."""
from dataclasses import FrozenInstanceError, replace
import json
import unittest
from unittest.mock import patch

from dcatpfi_tools.b3_public_names import PACKED_COMMAND, PUBLIC, internal_name
from fault_injection.b3 import service_quant_roles as roles
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_persistent_spec import (
    SCALE_NAME, WEIGHT_NAME, PersistentSpec, persistent_spec)


class PersistentSpecifications(unittest.TestCase):
    def test_recovery_is_specific_to_the_bound_scope(self):
        from types import SimpleNamespace as NS
        from dcatpfi_tools.service_control import site_recipe
        from fault_injection.b3.service_persistent_spec import command_recovery
        from fault_injection.b3.service_catalogue import describe, VOCAB_NAME, VOCAB
        self.assertEqual(describe(VOCAB_NAME, 'q4')['restore'], VOCAB.restore)
        for name in (WEIGHT_NAME, SCALE_NAME):
            spec = persistent_spec(name)
            unbound = site_recipe(NS(), name, {}, {})
            self.assertNotIn('快照', unbound['restore'] + unbound['metric'])
            self.assertNotIn('recovery', unbound)
            local = site_recipe(NS(snapshot_names=(name,)), name, {}, dict(site='bounded'))
            self.assertEqual(local['recovery'], 'BOUNDED_SNAPSHOT')
            self.assertIn('快照', local['restore'])
            summary = dict(name=name, execution_scope=spec.execution_scope, variant=spec.describe(),
                           recovery='RESTART_REQUIRED', executable=False, restart_authorized=False)
            bound = NS(combined_by_name={name:summary})
            recipe = site_recipe(bound, name, {}, {})
            self.assertEqual(recipe['recovery'], spec.describe()['recovery'])
            self.assertFalse(recipe['counts_as_online_clean'])
            self.assertEqual(recipe['physical_operands']['linear']['gain'], spec.linear.gain)
            self.assertEqual(recipe['physical_operands']['routed']['gain'], spec.routed.gain)
            if name == WEIGHT_NAME:
                self.assertIn('INT4', recipe['relation'])
                self.assertIn('INT8', recipe['relation'])
            for field, value in (('execution_scope','all_routed_w4_only'),('executable',True),
                                 ('recovery','BOUNDED_SNAPSHOT'),('variant',{})):
                with patch.dict(summary, {field:value}), self.assertRaisesRegex(RuntimeError,'COMBINED_SCALE_RECIPE'):
                    site_recipe(bound, name, {}, {})
            for resident,snapshot in ((False,False),(True,True)):
                with self.assertRaisesRegex(ValueError,'PERSISTENT_RECOVERY'):
                    command_recovery(name,resident=resident,snapshot=snapshot)
            self.assertEqual(command_recovery(spec.routed.name,resident=True,snapshot=False),
                             recipe['recovery'])

    def test_reviewed_names_and_encoding_specific_code_parameters(self):
        spec = persistent_spec(WEIGHT_NAME)
        self.assertEqual((spec.row, spec.public, spec.mode, spec.unit),
                         (2, 'weight.requant_bias', 'weight', 'persistent_weight'))
        self.assertEqual((spec.linear_name, spec.routed_name), (WEIGHT_NAME, roles.W4_CODE))
        self.assertEqual((spec.linear.bits, spec.linear.gain, spec.linear.version), (8, 96, '2.0.0'))
        self.assertEqual((spec.routed.bits, spec.routed.gain, spec.routed.version), (4, 6, '1.0.0'))
        self.assertEqual(spec.describe()['primitive'], 'signed_code_offset')

    def test_scale_domains_do_not_inherit_code_bits(self):
        spec = persistent_spec(SCALE_NAME)
        self.assertEqual((spec.row, spec.public, spec.mode, spec.unit),
                         (21, 'weight.scale_corruption', 'weight_scale', 'persistent_scale'))
        self.assertEqual(spec.linear_name, spec.routed_name)
        self.assertEqual(spec.describe()['primitive'], 'weight_scale_peak')
        for branch in (spec.linear, spec.routed):
            self.assertIsNone(branch.bits)
            self.assertEqual(branch.gain, 64)
            self.assertEqual(branch.name, SCALE_NAME)

    def test_serializable_evidence_uses_catalogue_and_is_not_a_grant(self):
        for name in (WEIGHT_NAME, SCALE_NAME):
            spec = persistent_spec(name)
            self.assertEqual(internal_name(spec.public), name)
            record = json.loads(json.dumps(spec.describe(), allow_nan=False))
            self.assertEqual(record['recovery'], 'RESTART_REQUIRED')
            for key in ('counts_as_online_clean', 'restart_authorized', 'qualification_granted'):
                self.assertIs(record[key], False)
            for attr, encoding in (('linear','W8A8_DYNAMIC'), ('routed','W4A8_DYNAMIC')):
                branch = getattr(spec, attr)
                edge = roles.semantics(branch.name)
                self.assertEqual(record[attr], dict(name=branch.name, encoding=encoding,
                    gain=edge['parameter']['value'], version=edge['version'], bits=edge['encoding_bits']))
                self.assertEqual(record['primitive'], edge['primitive'])
                self.assertEqual(record['unit'], edge['unit'])
                record[attr]['gain'] = -1
                self.assertGreater(spec.describe()[attr]['gain'], 0)
                with self.assertRaises(FrozenInstanceError):
                    branch.gain = 1
            with self.assertRaises(FrozenInstanceError):
                spec.name = 'other'

    def test_aliases_routed_only_names_and_unrelated_operators_have_no_joint_scope(self):
        for name in (None, 2, {}, [], 'weight.requant_bias', 'weight.scale_corruption',
                     roles.W4_CODE, PACKED_COMMAND, 'b3.row9.quant_saturation',
                     'b3.row2.weight_bit_corruption', WEIGHT_NAME+' '):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'SPEC_NAME'):
                persistent_spec(name)
        with self.assertRaisesRegex(ValueError, 'SPEC_NAME'):
            PersistentSpec(roles.W4_CODE)

    def test_only_the_routed_suffix_changes(self):
        for name, expected in ((WEIGHT_NAME, roles.W4_CODE), (SCALE_NAME, SCALE_NAME)):
            spec = persistent_spec(name)
            key = ['service','controller',19,name]
            self.assertEqual(spec.routed_key(key), ('service','controller',19,expected))
            self.assertEqual(spec.routed_key(tuple(key)), (*key[:3],expected))
            self.assertEqual(key[-1],name)
            for bad in (None, key[:3], [*key,True], ['',*key[1:]], [key[0],None,*key[2:]],
                        [*key[:2],True,name], [*key[:2],1.0,name], [*key[:2],0,name],
                        [*key[:3],roles.W4_CODE], [*key[:3],spec.public],
                        [*key[:3],SCALE_NAME if name==WEIGHT_NAME else WEIGHT_NAME]):
                with self.subTest(key=bad), self.assertRaisesRegex(ValueError, 'SPEC_KEY'):
                    spec.routed_key(bad)

    def test_wrong_gain_type_width_and_public_mapping_rejected(self):
        for name in (WEIGHT_NAME, SCALE_NAME):
            old = CONTRACTS[name]
            with patch.dict(CONTRACTS, {name:replace(old,gain=float(old.gain))}):
                with self.assertRaisesRegex(ValueError, 'SPEC_CONTRACT'):
                    persistent_spec(name)
        for bad in (6.0, 16):
            with patch.object(roles,'_PACKED',replace(roles._PACKED,gain=bad)):
                with self.assertRaisesRegex(ValueError, 'SPEC_CONTRACT'):
                    persistent_spec(WEIGHT_NAME)
        with patch.dict(PUBLIC, {'weight.requant_bias':PUBLIC['weight.scale_corruption']}):
            with self.assertRaisesRegex(ValueError, 'SPEC_COMMAND'):
                persistent_spec(WEIGHT_NAME)
