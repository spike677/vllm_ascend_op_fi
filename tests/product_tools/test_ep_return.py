"""Independent finite-row validation and stale or incomplete reader counterexamples."""
from copy import deepcopy
from unittest import TestCase
import torch

from dcatpfi_tools.service_ep_observer import row_evidence, floating
from ep_return import route
from ep_observation_review import one


def inputs():
    a = torch.ones((4,8), dtype=torch.bfloat16)
    a[2].view(torch.int16).fill_(0x7fc0)
    b = a.clone()
    b[2].view(torch.int16).fill_(0x7fff)
    hidden = torch.arange(4*2048, dtype=torch.bfloat16).reshape(4,2048)
    hidden[2] = float('nan')
    h = row_evidence(hidden,2048)
    # Simulated scatter math is out of scope. Its returned rows are a separate witness.
    local = (hidden[:2]+1).contiguous()
    events = [
        dict(call='token_dispatch',reference_rows=row_evidence(a,8),converted=floating(a)),
        dict(call='npu_moe_token_unpermute',received_rows=row_evidence(b,8),weights=floating(b),
             unpermuted=deepcopy(h)),
        dict(call='token_combine',combined=deepcopy(h)),
        dict(call='reduce_scatter',scatter_input=h,scatter_output=row_evidence(local,2048)),
        dict(call='finalize',returned=row_evidence(local[:1],2048))]
    return events,['valid','pad','dummy','pad'],1,2,1


class RowReturn(TestCase):
    def test_reference_scope(self):
        d = route(*inputs())
        self.assertEqual(d['counts']['dummy_nan_mismatch'],1)
        self.assertEqual(d['counts']['valid_exact'],1)
        self.assertEqual(d['counts']['valid_returned'],1)
        self.assertEqual(d['counts']['dummy_combine_nonfinite'],2048)
        self.assertEqual((d['expected_nan'],d['actual_nan']),(['7fc0'],['7fff']))

    def test_extra_finite_change_is_not_hidden(self):
        for row in (0,1):
            args = inputs()
            item = one(args[0],'npu_moe_token_unpermute')['received_rows']
            item['digests'][row] = 'f'*64
            with self.assertRaisesRegex(ValueError,'EP_ROW_PROBS_CHANGE'):
                route(*args)

    def test_bad_or_unrelated_payload(self):
        for code, reason in [('7f80','EP_NAN_ENCODING'),('7fc0','EP_NAN_ROW_BITS')]:
            args = inputs()
            one(args[0],'npu_moe_token_unpermute')['received_rows']['nan_bits'] = [code]
            with self.assertRaisesRegex(ValueError,reason):
                route(*args)

    def test_detect_changed_or_missing_row(self):
        for code, stage, key in [('EP_COMBINE_READER','token_combine','combined'),
                                 ('EP_RETURN_CROP','finalize','returned'),
                                 ('EP_RETURN_CROP','reduce_scatter','scatter_output')]:
            args = inputs()
            item = one(args[0],stage)[key]
            item['digests'][0] = 'f'*64
            with self.assertRaisesRegex(ValueError,code):
                route(*args)
        args = inputs()
        args[1][2] = 'valid'
        with self.assertRaisesRegex(ValueError,'EP_BUSINESS_FINITE'):
            route(*args)
