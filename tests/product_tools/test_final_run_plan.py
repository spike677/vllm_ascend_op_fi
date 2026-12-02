"""Planning must not let a representative bypass the final bundle gate."""
import unittest

from dcatpfi_tools.equivalence import ENVIRONMENT_FIELDS
from final_run_plan import partition


class ExactDeploymentPlan(unittest.TestCase):
    def entry(self, name, deployment='d', release='f', class_id='A.perturb'):
        env = {k: 'fixture' for k in ENVIRONMENT_FIELDS}
        env.update(tp=2, eager=True, model_config_sha256='1'*64,
            quant_model_description_sha256='2'*64,
            safetensors_index_sha256={'model.index.json': '3'*64},
            deployment_parameters={'max_model_len': 1024}, range={'max_tokens': 4},
            deployment_sha256=deployment*64, implementation_sha256=release*64)
        return dict(status='PASSED', mechanism=name, class_id=class_id,
            implementation_sha256=release*64, environment=env,
            review={'path': 'fixture.json', 'sha256': '4'*64})

    def test_same_class_other_deployment_needs_own_run(self):
        result = partition([self.entry('18.api_half'),
                            self.entry('18.variance_under4', deployment='e')], 'f'*64)
        self.assertEqual(len(result['runs']), 2)
        self.assertEqual(len(result['groups']), 2)

    def test_rf_same_deployment_reuses_one_representative(self):
        result = partition([self.entry('18.api_half'), self.entry('18.variance_under4')], 'f'*64)
        self.assertEqual(len(result['runs']), 1)
        self.assertTrue(result['groups'][0]['reuse_representative'])

    def test_prior_cannot_represent_rf_acceptance(self):
        result = partition([self.entry('18.api_half', release='a'),
                            self.entry('18.variance_under4')], 'f'*64)
        self.assertEqual(len(result['runs']), 2)
        self.assertEqual({r['purpose'] for r in result['runs']},
                         {'PRIOR_RELEASE_EQUIVALENCE', 'RF_CROSS_PROCESS_REPRESENTATIVE'})

    def test_all_prior_items_need_their_own_runs(self):
        result = partition([self.entry('18.api_half', release='a'),
                            self.entry('18.variance_under4', release='a')], 'f'*64)
        self.assertEqual(len(result['runs']), 2)
        self.assertFalse(result['groups'][0]['reuse_representative'])

    def test_missing_exact_identity_and_duplicate_refused(self):
        row = self.entry('18.api_half')
        del row['environment']['deployment_sha256']
        with self.assertRaisesRegex(ValueError, 'EXACT_DEPLOYMENT_SHA_REQUIRED'):
            partition([row], 'f'*64)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_ACCEPTANCE_MECHANISM'):
            partition([self.entry('18.api_half')]*2, 'f'*64)

    def test_pilot_uses_persistent_and_norm(self):
        result = partition([self.entry('18.api_half', release='a'),
            self.entry('external.row2_faulty_requant', class_id='W.quant', release='a')], 'f'*64)
        self.assertTrue(result['pilot_ready'])
        self.assertEqual([r['mechanism'] for r in result['pilot']],
                         ['external.row2_faulty_requant', '18.api_half'])
        self.assertFalse(result['qualification_granted'])
