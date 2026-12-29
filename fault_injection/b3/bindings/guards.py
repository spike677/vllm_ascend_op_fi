"""Forward observers must not replay native calls or strand a collective peer."""
import torch

from ..quant_squeeze_v2 import SqueezeV2, require


def recomputed(actual, expected):
    """One rounding step for a separately evaluated float expression only."""
    if (actual.shape != expected.shape or actual.dtype != expected.dtype
            or actual.device != expected.device or not actual.is_floating_point()):
        return False
    dtype = torch.float64 if actual.dtype == torch.float64 else torch.float32
    a, b = actual.to(dtype), expected.to(dtype)
    bound = torch.maximum(a.abs(),b.abs()) * torch.finfo(actual.dtype).eps
    return bool((torch.isfinite(a) & torch.isfinite(b) & ((a-b).abs() <= bound)).all())


def code(exc):
    message = str(exc)
    return message if message.isidentifier() and message.isupper() else type(exc).__name__


def reject(owner, exc, site, *, counted=False):
    reason = code(exc)
    owner.rejected += 1
    if not counted:
        owner.stats.record('FAILED',error=reason)
    if owner.first_failure is None:
        owner.first_failure = dict(code=reason,site=site,step=owner.steps,
                                   rank=getattr(owner.module,'member',None))
        if hasattr(owner,'details'):
            owner.details['first_failure'] = owner.first_failure


def consensus(group, prepare, mismatch, *, equal=True):
    """Prepare locally, vote also on refusal, then take the same branch."""
    try:
        packet = (None,prepare())
    except Exception as exc:
        packet = (code(exc),None)
    receipts = [None]*len(group.ranks)
    torch.distributed.all_gather_object(receipts,packet,group=group.cpu_group)
    for problem,_ in receipts:
        if problem:
            raise ValueError(problem)
    values = [item for _,item in receipts]
    require(not equal or all(v == values[0] for v in values),mismatch)
    return values


class GuardedBinding(SqueezeV2):
    def dispatch_checked(self, site, call, base, verify, args, kwargs):
        # A callback may validate either before or after the native call.
        # Failures from the native call itself are never observer failures.
        called = returned = False
        result = None
        def native(*a,**kw):
            nonlocal called,returned,result
            require(not called,'DUPLICATE_NATIVE_CALL')
            called = True
            result = base(*a,**kw)
            returned = True
            return result

        failures, rejects = self.stats.counts['failed'], self.rejected
        try:
            verify()
            return call(native,*args,**kwargs)
        except Exception as exc:
            if (called and not returned) or str(exc) in (
                    'PAGED_RESTORE','PCP_RESTORE_DRIFT','QMM_INPUT_RESTORATION'):
                raise
            if self.rejected == rejects:
                reject(self,exc,site,counted=self.stats.counts['failed'] != failures)
            return result if returned else base(*args,**kwargs)
