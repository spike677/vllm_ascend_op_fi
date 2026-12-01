import unittest
from types import SimpleNamespace
from public_quant31 import configure, MECHANISMS
from demoncat.runtime.vllm_ascend.worker_extension.quant_rows_binding import options_for


class Public31(unittest.TestCase):
    def test_missing_options_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError,'QUANT_ROWS_TRUSTED_OPTIONS_REQUIRED'):
            options_for(SimpleNamespace(),MECHANISMS[0])

    def test_existing_routes_explicit_defaults_and_no_qualification(self):
        worker=SimpleNamespace()
        for m in MECHANISMS:
            result=configure(worker,{'mechanism':m})
            self.assertFalse(result['qualification_granted'])
            options=options_for(worker,m)
            self.assertEqual(options.target_occurrence,'all_matching')
            self.assertEqual(options.requant_scale_source,'input_scale')
            self.assertEqual(options.mode,'pertoken_stale')
            self.assertEqual(options.target_count,3)

    def test_cannot_reconfigure_live_binding(self):
        worker=SimpleNamespace(_demoncat_continuous_bindings={'active':object()})
        with self.assertRaisesRegex(RuntimeError,'QUANT_ROWS_CONFIGURE_BEFORE_ATTACH'):
            configure(worker,{'mechanism':MECHANISMS[0]})
        self.assertFalse(hasattr(worker,'_dcat_quant_rows_options'))

    def test_no_arbitrary_options_or_other_mechanism(self):
        for payload in ({'mechanism':'34.shape_splitk_cast'},
                        {'mechanism':MECHANISMS[0],'strength':999}, {}):
            with self.assertRaisesRegex(ValueError,'PUBLIC31_EXPLICIT_MECHANISM_REQUIRED'):
                configure(SimpleNamespace(),payload)
