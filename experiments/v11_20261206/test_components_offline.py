import copy
import unittest
from fault_injection.b3.component_interfaces import INTERFACES, IMPLEMENTATIONS
from fault_injection.b3.component_profile import ComponentCandidate, DeploymentProfile, select_candidate
from role_matcher_offline import compare, RoleMatcher, TargetSpec
from tools.component_change_impact import impact


class ComponentTests(unittest.TestCase):
    def test_nine_dimensions_and_control_are_metadata_only(self):
        self.assertEqual(len(INTERFACES),10)
        self.assertTrue(all(x.metadata_only for x in IMPLEMENTATIONS))
        from pathlib import Path
        import fault_injection.b3.component_interfaces as declarations
        self.assertTrue(all((Path(declarations.__file__).parent / name).is_file()
                            for item in IMPLEMENTATIONS for name in item.source_files))
        p=DeploymentProfile((0,1),tuple(ComponentCandidate('Storage','nd','p',r) for r in (0,1)),'source')
        self.assertFalse(p.describe()['qualification_granted'])
        self.assertEqual(p.describe()['status'],'FACTS_ONLY')

    def test_confidence_does_not_disambiguate_or_fill_missing_rank(self):
        choices=[ComponentCandidate('Storage','nd','p',0,confidence=.99),ComponentCandidate('Storage','nz','p',0,confidence=.01)]
        self.assertEqual(select_candidate(choices)['reason'],'COMPONENT_AMBIGUOUS')
        with self.assertRaisesRegex(ValueError,'MISSING_RANK'):DeploymentProfile((0,1),tuple(choices),'live')

    def test_source_missing_facts_never_grants_confirmation(self):
        c=ComponentCandidate('Runner','prepared','runner',0,missing_facts=('batch',),confidence=1)
        self.assertEqual(select_candidate([c])['status'],'UNKNOWN')
        with self.assertRaisesRegex(ValueError,'CANDIDATE_INVALID'):
            ComponentCandidate('Topology','norm','p',0,proxy=True)

    def test_all_65_names_67_recipes_two_ranks_match_independent_inventory(self):
        r=compare()
        self.assertEqual(r['status'],'PASS')
        self.assertEqual((r['public_names'],r['internal_recipes'],len(r['rows'])),(65,67,134))
        self.assertFalse(r['product_resolver_switched'])
        self.assertEqual(sum(x['missing_live_target_declaration'] for x in r['rows']),8)

    def test_role_json_cannot_grant_pass_and_missing_geometry_is_not_filled(self):
        r=RoleMatcher({'modules':[]})
        with self.assertRaisesRegex(ValueError,'CANNOT_GRANT_PASS'):
            r.resolve(TargetSpec('foo',0),[{'path':'x','status':'PASS'}])
        with self.assertRaisesRegex(ValueError,'FACTS_MISSING'):
            r.resolve(TargetSpec('vision.patch_conv3d',0))
        self.assertEqual(r.resolve(TargetSpec('new_role',0))['status'],'UNKNOWN')

    def test_shared_runner_impact_expands_to_every_name(self):
        r=impact(['fault_injection/b3/runner_adapters.py'])
        self.assertEqual(len(r['retest_names']),65)
        self.assertTrue(all(x['previous_evidence_status']=='HISTORICAL_ONLY' for x in r['evidence']))
        self.assertFalse(r['hardware_run_authorized'])

    def test_unknown_product_file_requires_review_and_metadata_has_no_effect(self):
        r=impact(['fault_injection/b3/not_mapped.py'])
        self.assertEqual(r['decision'],'REVIEW_REQUIRED')
        self.assertEqual(len(r['retest_names']),65)
        r=impact(['fault_injection/b3/component_interfaces.py'])
        self.assertEqual(r['retest_names'],[])

    def test_non_shared_change_only_affects_dependent_names(self):
        r=impact(components=['Quantization'])
        self.assertGreater(len(r['retest_names']),0)
        self.assertLess(len(r['retest_names']),65)
        self.assertNotIn('norm.output_gain',r['retest_names'])


if __name__=='__main__':unittest.main()
