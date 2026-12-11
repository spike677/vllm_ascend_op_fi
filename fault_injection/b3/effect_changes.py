"""Bounded per-target numeric summaries; CPU readback only at control boundaries."""
import torch
from torch.utils._python_dispatch import _disable_current_modes
from fault_injection.effect_summary import numeric_change


class EffectChanges:
    def __init__(self):
        self.rows = {}

    def observe(self, site, before, after, *, frame, request_ids, component='value'):
        if before is after:
            return
        if before.shape != after.shape or before.dtype != after.dtype:
            raise ValueError('B3_EFFECT_UNMATCHED_VALUES')
        key = (site, component)
        with _disable_current_modes():
            a, b = before.detach().reshape(-1), after.detach().reshape(-1)
            # Integer values cannot be NaN/Inf. Avoid device fallbacks for
            # these predicates on the full INT8 weight tensor.
            integral = not a.is_floating_point() and not a.is_complex()
            if integral:
                fa = fb = torch.ones_like(a, dtype=torch.bool)
                nan_a = nan_b = pos_b = neg_b = torch.zeros_like(a, dtype=torch.bool)
            else:
                fa, fb = torch.isfinite(a), torch.isfinite(b)
                nan_a, nan_b = torch.isnan(a), torch.isnan(b)
                pos_b, neg_b = torch.isposinf(b), torch.isneginf(b)
            changed = ~(a.eq(b) | (nan_a & nan_b))
            finite = fa & fb
            # BF16/FP16 and INT8 inputs are promoted before subtraction.
            delta = (b.float() - a.float()).abs()
            valid_delta = finite & torch.isfinite(delta)
            totals = torch.stack((changed.sum(), finite.sum(), (finite & ~torch.isfinite(delta)).sum(),
                (fa & nan_b).sum(), (fa & pos_b).sum(),
                (fa & neg_b).sum(), (~fa & fb).sum(), (~fa).sum(), (~fb).sum()))
            maximum = torch.where(valid_delta, delta, torch.zeros_like(delta)).max() if a.numel() else torch.zeros((), device=a.device)
            row = self.rows.get(key)
            if row is None:
                # At most 8 aligned values, sampled from the first observed
                # invocation. Totals above always cover all observed elements.
                n = min(8, a.numel())
                row = self.rows[key] = dict(totals=totals, maximum=maximum,
                    before=a[:n].clone(), after=b[:n].clone(), calls=1, elements=a.numel(),
                    frame=frame, request_ids=list(request_ids), dtype=str(a.dtype))
            else:
                row['totals'].add_(totals)
                row['maximum'] = torch.maximum(row['maximum'], maximum)
                row['calls'] += 1
                row['elements'] += a.numel()

    def report(self, site):
        result = []
        with _disable_current_modes():
            for (name, component), row in self.rows.items():
                if name != site:
                    continue
                values = row['totals'].cpu().tolist()
                samples = numeric_change(row['before'].cpu(), row['after'].cpu())
                result.append(dict(component=component, calls=row['calls'], elements=row['elements'],
                    **dict(zip(('changed_elements','finite_pair_elements','finite_difference_overflow',
                        'finite_to_nan','finite_to_positive_inf','finite_to_negative_inf',
                        'nonfinite_to_finite','before_nonfinite','after_nonfinite'), values)),
                    max_abs_diff_finite=float(row['maximum'].cpu()) if values[1] > values[2] else None,
                    samples=samples['samples'], sample_scope='FIRST_CALL_FIRST_EIGHT_ELEMENTS',
                    sample_frame=row['frame'], sample_request_ids=row['request_ids'],
                    comparison='SAME_ACTUAL_VALUES_BEFORE_AFTER', qualification_granted=False))
        return result

    def report_all(self):
        return {site: self.report(site) for site in dict.fromkeys(site for site, _ in self.rows)}


def observe(runtime, site, before, after, component='value'):
    collector = getattr(runtime, 'effect_changes', None)
    if collector is not None:
        collector.observe(site, before, after, frame=runtime.sequence,
                          request_ids=runtime.request_ids, component=component)
