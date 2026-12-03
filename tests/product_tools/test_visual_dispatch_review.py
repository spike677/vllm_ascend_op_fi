import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/overnight_20261203'))
from review_visual_dispatch import CLASS, MRO, PINS, review_dispatch, review_survey


def observed():
    methods = {}
    for name, (module, qualname, digest) in PINS.items():
        methods[name] = dict(type='builtins.function', stored_on_instance=False,
            module=module, qualname=qualname, sha256=digest,
            wrapped_attribute_present=False, class_function_matches={name: True})
    methods['_forward_method'] = dict(methods['forward_oot'], type='builtins.method',
                                      stored_on_instance=True, bound_to_this_object=True)
    return dict(class_name=CLASS, mro=MRO[:], methods=methods, methods_executed=False)


class VisualDispatchReviewTests(unittest.TestCase):
    def test_pinned_dispatch_is_only_metadata_not_qualification(self):
        result = review_dispatch(observed())
        self.assertEqual(result['status'], 'DISPATCH_IDENTITY_REVIEWED')
        for key in ('qualification_granted', 'forward_execution_proven', 'product_admission_changed'):
            self.assertIs(result[key], False)

    def test_reject_foreign_self_same_name_different_function_wrapper_and_unknown_source(self):
        changes = [('_forward_method', 'bound_to_this_object', False),
            ('_forward_method', 'class_function_matches', {'forward_oot': False}),
            ('_forward_method', 'wrapped_attribute_present', True),
            ('_forward_method', 'type', 'builtins.function'),
            ('forward_oot', 'sha256', '0' * 64),
            ('forward', 'stored_on_instance', True),
            ('_forward_conv', 'wrapped_attribute_present', True)]
        for method, key, value in changes:
            with self.subTest(method=method, key=key):
                dispatch = observed(); dispatch['methods'][method][key] = value
                self.assertEqual(review_dispatch(dispatch)['status'], 'NEEDS_ADAPTATION')

    def test_r15_missing_identity_is_not_upgraded_by_source_sha(self):
        dispatch = observed()
        for method in dispatch['methods'].values(): method.pop('class_function_matches')
        self.assertEqual(review_dispatch(dispatch)['status'], 'NEEDS_ADAPTATION')

    def test_missing_visual_target_rank_and_readonly_flags_are_refused(self):
        rows = [dict(rank=rank, authority_installed=False, permits_installed=False,
            injection_performed=False, model_tensors_read=False,
            inventory=dict(modules=[dict(path='visual.patch_embed.proj', dispatch=observed())]))
            for rank in (0, 1)]
        self.assertEqual(review_survey(rows)['status'], 'DISPATCH_IDENTITY_REVIEWED')
        for mutation in ('rank', 'target', 'readonly'):
            wrong = copy.deepcopy(rows)
            if mutation == 'rank': wrong[1]['rank'] = 0
            elif mutation == 'target': wrong[1]['inventory']['modules'] = []
            else: wrong[1]['permits_installed'] = True
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): review_survey(wrong)


if __name__ == '__main__': unittest.main()
