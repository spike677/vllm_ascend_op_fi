import unittest
from calibrate_composition_v3 import observation,proof_quality,attribute,semantic_result


class Tests(unittest.TestCase):
    def test_refusal_without_no_write_proof_is_not_negative_observation(self):
        self.assertEqual(observation({'status':'REFUSED'}),'INCOMPLETE_OBSERVATION')
        self.assertEqual(observation({'status':'REFUSED','unchanged_before_arm':True}),'OBSERVED_CLOSED_BEFORE_WRITE')
        self.assertEqual(observation({'status':'FAILED'}),'INCOMPLETE_OBSERVATION')

    def test_legacy_matched_flags_are_not_v3_source_join(self):
        self.assertEqual(proof_quality({'conditions':{'sharing':{'state':'MATCHED'}}}),'LEGACY_SHARED_M1_NOT_V3_SEMANTIC_JOIN')
        self.assertEqual(proof_quality({}),'NO_ROLE_WIRING')

    def test_adapter_bug_not_relabelled_as_model_inapplicability(self):
        self.assertEqual(attribute({'code':"'AscendSampler' object has no attribute 'shard_indices'"},None),'ADAPTER_DEFECT_SAMPLER_ROUTED_THROUGH_HEAD_GUARD')
        self.assertEqual(attribute({'code':'unreviewed'},None),'REQUIRES_SOURCE_ATTRIBUTION')

    def test_reviewed_negative_is_separate_from_a_positive_runtime_join(self):
        negative={'prediction':{'state':'EXPECTED_CLOSED'}}
        self.assertEqual(semantic_result('LEGACY_SHARED_M1_NOT_V3_SEMANTIC_JOIN','OBSERVED_CLOSED_BEFORE_WRITE',negative),('V3_SOURCE_NEGATIVE',True))
        self.assertEqual(semantic_result('LEGACY_SHARED_M1_NOT_V3_SEMANTIC_JOIN','INCOMPLETE_OBSERVATION',negative),('V3_SOURCE_NEGATIVE',False))
        self.assertEqual(semantic_result('LEGACY_SHARED_M1_NOT_V3_SEMANTIC_JOIN','OBSERVED_OPEN',negative),('V3_SOURCE_NEGATIVE',False))
        self.assertEqual(semantic_result('V3_SOURCE_JOIN','INCOMPLETE_OBSERVATION',None),('V3_SOURCE_JOIN',False))
