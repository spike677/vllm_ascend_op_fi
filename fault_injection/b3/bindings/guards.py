"""Forward observers must not replay native calls or strand a collective peer."""
import torch

from ..quant_squeeze_v2 import SqueezeV2, require


def recomputed(actual, expected, *, rounds=4):
    """Bound separately rounded floating expressions, never stored byte verification."""
    if (actual.shape != expected.shape or actual.dtype != expected.dtype
            or actual.device != expected.device or not actual.is_floating_point()):
        return False
    dtype = torch.float64 if actual.dtype == torch.float64 else torch.float32
    a, b = actual.to(dtype), expected.to(dtype)
    info = torch.finfo(actual.dtype)
    bound = torch.maximum(a.abs(),b.abs()).clamp_min(info.tiny) * (rounds * info.eps)
    return bool((torch.isfinite(a) & torch.isfinite(b) & ((a-b).abs() <= bound)).all())


def code(exc):
    message = str(exc)
    return message if message.isidentifier() and message.isupper() else type(exc).__name__


def reject(owner, exc, site, *, counted=False):
    reason = code(exc)
    owner.rejected = getattr(owner,'rejected',0) + 1
    if not counted and hasattr(owner,'stats'):
        owner.stats.record('FAILED',error=reason)
    if getattr(owner,'first_failure',None) is None:
        owner.first_failure = dict(code=reason,site=site,step=getattr(owner,'steps',0),
                                   rank=getattr(getattr(owner,'module',None),'member',None))
        if isinstance(getattr(owner,'details',None),dict):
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


def irreversible(exc):
    return str(exc).endswith(('_TAIL_UNRESTORED','_NOT_RESTORED')) or str(exc) in {
        'PAGED_RESTORE','PCP_RESTORE_DRIFT','QMM_INPUT_RESTORATION','QMM_SET_RESTORE',
        'QKV_REPLICA_RESTORE','EXPERT_CODE_RESTORE','SAMPLE_NOISE_RESTORED',
        'EP_PACKET_RESTORE','NATIVE_RESTORE','TEXT_PLAN_RESTORE','READ_RESTORE'}


class _Forward:
    """Track completion without losing the captured operator's method identity."""
    def __init__(self, original):
        self.__wrapped__ = original
        self.running = False
        self.returned = False

    def __getattr__(self, name):
        return getattr(self.__wrapped__, name)

    def __call__(self, *args, **kwargs):
        self.running = True
        result = self.__wrapped__(*args, **kwargs)
        self.running = False
        if not self.returned:
            self.result, self.returned = result, True
        return result


def original(fn):
    return fn.__wrapped__ if type(fn) is _Forward else fn


def observe(owner, site, call, base, args, kwargs):
    """On an observer failure join the original collective exactly once."""
    native = _Forward(base)
    stats = getattr(owner,'stats',None)
    failed = stats.counts['failed'] if stats is not None else 0
    rejected = getattr(owner,'rejected',0)
    try:
        return call(native,*args,**kwargs)
    except Exception as exc:
        if native.running or irreversible(exc):
            raise
        if getattr(getattr(owner,'tail_lease',None),'outstanding',False):
            raise RuntimeError('KV_TAIL_UNRESTORED') from exc
        if getattr(owner,'rejected',0) == rejected:
            reject(owner,exc,site,counted=stats is not None and stats.counts['failed'] != failed)
        return native.result if native.returned else base(*args,**kwargs)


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
            if (called and not returned) or irreversible(exc):
                raise
            if self.rejected == rejects:
                reject(self,exc,site,counted=self.stats.counts['failed'] != failures)
            return result if returned else base(*args,**kwargs)
