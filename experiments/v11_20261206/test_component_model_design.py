import copy
import json
import os
from pathlib import Path
import unittest
from experiments.v11_20261206.component_model_design import ROOT, DOCS, OUT, INTERFACES, applicability, load, profile_v2, source_fact
FACTS_ROOT=Path(os.environ.get('DCAT_P3_FACTS_ROOT',ROOT))


class ComponentDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog=load(DOCS/'entry-contract-catalog.json')
        cls.surveys={g:load(FACTS_ROOT/'.codex-tmp/v2-20261209'/g/'survey-before.json')
                     for g in ('qwen38-w05','qwen4-w01')}

    def test_all_contracts_have_interface_and_original_binding(self):
        split=load(OUT/'contract-split-38.json')
        self.assertEqual([r['id'] for r in split],[f'C{i:02}' for i in range(1,39)])
        self.assertTrue(all(r['interface_requirement'] and r['current_implementation']['source_refs'] for r in split))
        self.assertEqual(len(INTERFACES),38)

    def test_qwen38_has_no_silent_name_state_changes(self):
        rows=applicability(self.surveys['qwen38-w05'],self.catalog)
        self.assertEqual(len(rows),65)
        self.assertTrue(all(r['difference'] is None and not r['allowed'] for r in rows))

    def test_qwen4_six_weight_gaps_are_explicit_not_auto_opened(self):
        rows=applicability(self.surveys['qwen4-w01'],self.catalog)
        changed={r['public_name'] for r in rows if r['difference']}
        self.assertEqual(changed,{'weight.'+n for n in ('bitflip_sign','precision','random','requant_bias','sign_corruption','zero')})
        self.assertTrue(all(not r['allowed'] for r in rows))

    def test_unknown_dtype_is_not_known_unsupported(self):
        survey=copy.deepcopy(self.surveys['qwen4-w01'])
        for r in survey['ranks']:
            for m in r['model_capabilities']['modules']:
                if m['path'].endswith('.self_attn.o_proj'):m['parameters'].pop('weight',None)
        rows=applicability(survey,self.catalog)
        self.assertTrue(all('CURRENT_WEIGHT_INT8_GUARD' not in r['known_false'] for r in rows))

    def test_offline_even_all_pass_does_not_grant_live_permission(self):
        survey=copy.deepcopy(self.surveys['qwen38-w05'])
        for r in survey['ranks']:
            for binding in r['deployment']['bindings'].values():binding['status']='PASS'
        rows=applicability(survey,self.catalog)
        self.assertTrue(all(not r['allowed'] for r in rows))
        self.assertTrue(any('LIVE_CONFIRMATION_NOT_RUN' in r['unproven'] for r in rows))

    def test_static_config_is_not_an_installed_model_profile(self):
        profiles=load(OUT/'fixture-profiles.json')
        self.assertEqual(len(profiles),4)
        static=profiles[-1]
        self.assertEqual(len(static['profiles']),2)
        self.assertTrue(all(r['implementation_state']=='SOURCE_CANDIDATE_ONLY' for r in static['profiles']))
        self.assertTrue(all(r['runner']=='UNKNOWN_NO_LIVE_RUNNER' for r in static['profiles']))
        with self.assertRaisesRegex(ValueError,'DEFINITION_MISSING'):
            source_fact(FACTS_ROOT/'.codex-tmp/v2-offline-032/vllm/transformers_utils/configs/deepseek_v41.py',['ImaginaryConfig'])

    def test_all_65_targets_saved_without_claiming_new_resolver_equivalence(self):
        targets=load(OUT/'target-specs-baseline.json')
        self.assertEqual(len({r['public_name'] for r in targets['rows']}),65)
        self.assertEqual(len({r['internal_name'] for r in targets['rows']}),67)
        self.assertEqual({r['rank'] for r in targets['rows']},{0,1})
        self.assertTrue(all(r['target_set_sha256'] in targets['target_sets'] for r in targets['rows']))
        self.assertTrue(all(r['implementation_equivalence'].startswith('PENDING') for r in targets['rows']))

    def test_actual_generic_weight_still_rejects_bf16(self):
        import torch
        from fault_injection.b3.generic import transform,RECIPES
        with self.assertRaisesRegex(ValueError,'INT8_WEIGHT_REQUIRED'):
            transform(torch.ones(4,dtype=torch.bfloat16),RECIPES['generic.weight.zero'],site='fixture')


if __name__=='__main__':unittest.main()
