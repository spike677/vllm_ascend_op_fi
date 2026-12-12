import unittest
from unittest.mock import Mock
from fault_injection.b3.official_v1_norm import IMAGES, MODEL, NAME, ROLE, reviewed
from fault_injection.b3.component_registry import ComponentRegistry, UnreviewedPath
from fault_injection.b3.recipes import recipe


class OfficialV1Tests(unittest.TestCase):
    def test_only_reviewed_variants_and_model(self):
        module, cls=MODEL.rsplit('.',1)
        obj=type(cls,(),{'__module__':module})()
        self.assertIsNone(reviewed('sha256:'+'0'*64))
        for image in IMAGES:
            reg=ComponentRegistry(image,model=obj)
            evidence=reviewed(image)['model_role_wiring'][MODEL][ROLE]['source_evidence'][0]
            reg.source=Mock(return_value=evidence)
            case=recipe(NAME)[0]
            a,b=object(),object()
            row=reg.preflight(case,[('in',a),('post',b)])
            self.assertTrue(row['eligible_for_role_trial'])
            self.assertFalse(row['qualification_granted'])
            self.assertFalse(reg.preflight(case,[('in',a),('post',a)])['eligible_for_role_trial'])
            with self.assertRaisesRegex(UnreviewedPath,'VARIANT'):
                reg.preflight(dict(case,name='other'),[('in',a)])
            with self.assertRaisesRegex(UnreviewedPath,'COMPONENT_ROLE'):
                reg.role('decoder.logits')
            reg.source=Mock(return_value=dict(evidence,sha256='0'*64))
            with self.assertRaisesRegex(UnreviewedPath,'SOURCE_CHANGED'):reg.role(ROLE)
            reg.model=object()
            with self.assertRaisesRegex(UnreviewedPath,'COMPOSITION_REVIEW_REQUIRED'):reg.role(ROLE)
