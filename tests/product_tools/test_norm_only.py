"""Row 18 incremental trial. Exercise selection and rejection only, no device or service."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fault_injection.b3.service_text_replica import NAMES
from test_combined_trial import read_trial
from tools.service_validation import build_dedicated, paired_text_archive, visual_cases as cases


NAME = 'b3.row18.norm_output'
TASK = 'q4-dp-text'
HISTORICAL = dict(model='q4', operation='dedicated-visual', protocol=TASK, api_count=1)
NORM = dict(HISTORICAL, exercise=cases.NORM_ONLY)


class NormOnly(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, DCAT_SERVICE_PROFILE='q4',
                                     DCAT_DEDICATED_DP='isolated-q4-2x1', DCAT_DEDICATED_TASK=TASK))

    def test_readonly_catalogue_and_legacy_scope_are_unchanged(self):
        old = read_trial(HISTORICAL)
        new = read_trial(NORM)
        self.assertEqual(len(old['ORDER']), 5)
        self.assertEqual(set(old['EXERCISES']), set(NAMES))
        for field in ('COMMAND', 'ORDER', 'PUBLIC', 'TEXT_LENGTH'):
            self.assertEqual(new[field], old[field])
        self.assertEqual(new['EXERCISES'], [NAME])
        self.assertEqual(new['PUBLIC'][NAME], 'norm.output_gain')
        self.assertFalse(new['TEXT_CONTROL'] or new['NUMERIC'] or new['DIRECT'])
        control = read_trial(dict(HISTORICAL, text_control='no-grant.1'))
        self.assertTrue(control['TEXT_CONTROL'])
        self.assertEqual(control['EXERCISES'], old['ORDER'])

    def test_dual_entry_arguments_and_paired_inputs(self):
        trial = read_trial(NORM)
        schedule = cases.text_waves(NAME)
        hashes = cases.text_hashes(NAME)
        self.assertEqual(schedule, [[0], [1, 2], [3, 4, 5]])
        for registry in (False, True):
            calls, requests = [], []
            def infer(label, indices, *, variant, **kw):
                self.assertEqual(variant, NAME)
                self.assertEqual(schedule[len(requests)], indices)
                requests.append(label)
                return [dict(input_sha256=d) for d in hashes[len(requests)-1]]
            def command(label, argv):
                calls.append(argv)
                if label.endswith('-open'):
                    raise ValueError('STOP_BEFORE_INSTALL')
            exercise = trial['exercise']
            with patch.dict(exercise.__globals__, command=command, infer=infer, idle=lambda _: None):
                with self.assertRaisesRegex(ValueError, 'STOP_BEFORE_INSTALL'):
                    exercise(NAME, registry)
            self.assertEqual(len(requests), len(schedule))
            self.assertEqual(calls[-1], ['dcatpfi-registry', 'enable', trial['section']('norm.output_gain')]
                             if registry else ['dcat', 'inject', 'norm.output_gain'])

    def test_reject_mixed_scope_and_wrong_selector(self):
        for changes in (dict(norm_only=1), dict(dp_text=False), dict(api_count=2),
                        dict(dp_cache=True), dict(text_control=True), dict(dp_attention=True),
                        dict(quant_sample=True), dict(individual_only=True), dict(saturation_soak=True)):
            options = dict(api_count=1, dp_text=True, norm_only=True)
            with self.assertRaises(ValueError):
                build_dedicated.stage(None, None, **dict(options, **changes))
        for changes in (dict(protocol='q4-dp-roles'), dict(exercise=cases.QSA_SHARED),
                        dict(api_count=2), dict(text_control='no-grant.1'), dict(layers='3')):
            with self.assertRaises(ValueError):
                read_trial(dict(NORM, **changes))
        for names in ([n for n in NAMES if n != NAME], [NAME], [*NAMES, NAME]):
            with self.assertRaisesRegex(ValueError, 'NORM_ONLY_TARGET'):
                cases.direct_targets(TASK, names, cases.NORM_ONLY)
        with self.assertRaisesRegex(ValueError, 'NORM_ONLY_TARGET'):
            cases.direct_targets('q4-dp-cache', NAMES, cases.NORM_ONLY)

    def test_archive_rejects_incomplete_or_expanded_grants(self):
        def check(profile, targets, catalogue=NAMES):
            window = SimpleNamespace(profile=profile, pre=dict(variants=dict.fromkeys(catalogue)),
                                     doc=lambda _: dict(targets=dict.fromkeys(targets)), done=dict(results=[]))
            paired_text_archive.review(window)
        for profile, targets in ((NORM, NAMES), (NORM, []), (NORM, ['b3.row30.norm_variance_over']),
                                 (HISTORICAL, [NAME])):
            with self.assertRaisesRegex(ValueError, 'TEXT_NAMES'):
                check(profile, targets)
        with self.assertRaisesRegex(ValueError, 'TEXT_NAMES'):
            check(NORM, [NAME], catalogue=[NAME])
        with self.assertRaisesRegex(ValueError, 'TEXT_EXERCISE'):
            check(dict(NORM, exercise='unknown'), [NAME])
        # Both exact grants still need complete, distinct dcat and registry receipts.
        for profile, targets in ((NORM, [NAME]), (HISTORICAL, NAMES)):
            with self.assertRaisesRegex(ValueError, 'TEXT_MISSING'):
                check(profile, targets)
