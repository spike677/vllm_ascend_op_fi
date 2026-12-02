"""Failure containment at explicit model boundaries; never replays computation.

A state belongs to one owner/generation on one rank. Only the fixed host control
boundary may decide B after normal recovery. Unknown writes and unsupported
continuations remain C. Control-plane exceptions do not pass through this API.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

_CURRENT = ContextVar('dcat_model_failure_boundary', default=None)
UNSET = object()


def current():
    return _CURRENT.get()


class BoundaryState:
    def __init__(self, owner, generation, rank, *, writes_accounted=False):
        if not owner or type(generation) is not int or generation < 1 or type(rank) is not int or rank < 0:
            raise ValueError('FAILURE_BOUNDARY_IDENTITY_REQUIRED')
        self.owner, self.generation, self.rank = owner, generation, rank
        self.writes_accounted = writes_accounted
        self.writes = {}
        self.first_failure = None
        self.classification = None
        self.recovery = None

    @contextmanager
    def active(self):
        token = _CURRENT.set(self)
        try:
            yield self
        finally:
            _CURRENT.reset(token)

    def begin_write(self, key):
        # Record submission BEFORE invoking the device operation. An exception
        # while copying cannot be misreported as an unwritten region.
        if self.first_failure is not None:
            raise RuntimeError('FAILED_FAULT_SCOPE_REFUSES_NEW_WRITE')
        self.writes[key] = 'SUBMITTED'

    def complete_write(self, key):
        if self.writes.get(key) != 'SUBMITTED':
            raise ValueError('WRITE_SUBMISSION_NOT_RECORDED')
        self.writes[key] = 'COMPLETED'

    def fail(self, error, boundary, *, resumable):
        if self.first_failure is None:
            self.first_failure = dict(type=type(error).__name__, message=str(error),
                boundary=boundary, resumable=resumable, writes=deepcopy(self.writes))
        if not resumable:
            self.classification = 'C'
        elif self.classification != 'C':
            self.classification = ('A' if self.writes_accounted and not self.writes
                                   else 'RECOVERY_PENDING')
        return self.classification

    def snapshot(self):
        return dict(owner=self.owner, generation=self.generation, rank=self.rank,
            writes_accounted=self.writes_accounted,
            failure=deepcopy(self.first_failure), writes=deepcopy(self.writes),
            classification=self.classification,
            recovery_required=self.classification in ('C', 'RECOVERY_PENDING'),
            inference_allowed=self.classification not in ('C', 'RECOVERY_PENDING'),
            recovery=deepcopy(self.recovery))


def invoke(callback, *args, boundary, fallback=UNSET, state=None, **kwargs):
    """Fallback must already exist; a callable fallback is never executed."""
    state = state or current()
    if state is None:
        return callback(*args, **kwargs)
    try:
        with state.active():
            return callback(*args, **kwargs)
    except Exception as error:
        resumable = fallback is not UNSET and boundary != 'collective'
        state.fail(error, boundary, resumable=resumable)
        if not resumable:
            raise
        return fallback


def pre_hook(callback, *, with_kwargs=False, state=None):
    def wrapped(module, args, *tail):
        # PyTorch None means retain the original inputs, including kwargs.
        return invoke(callback, module, args, *tail, boundary='pre_hook', fallback=None, state=state)
    return wrapped


def post_hook(callback, *, with_kwargs=False, state=None):
    def wrapped(module, args, *tail):
        if len(tail) != (2 if with_kwargs else 1):
            raise ValueError('POST_HOOK_SIGNATURE_MISMATCH')
        output = tail[-1]
        # None output from an always_call hook is not proof that forward ran.
        fallback = output if output is not None else UNSET
        return invoke(callback, module, args, *tail, boundary='post_hook', fallback=fallback, state=state)
    return wrapped


def operator_call(adapter, original, *args, state=None, boundary='operator', **kwargs):
    """Adapter receives an exactly-once call-through; only its real result is reusable."""
    state = state or current()
    if state is None:
        return adapter(original, *args, **kwargs)
    result = UNSET
    called = False
    def once(*call_args, **call_kwargs):
        nonlocal result, called
        if called:
            raise RuntimeError('FAULT_RECOVERY_MUST_NOT_REPLAY_OPERATOR')
        called = True
        result = original(*call_args, **call_kwargs)
        return result
    try:
        with state.active():
            return adapter(once, *args, **kwargs)
    except Exception as error:
        if state is None:
            raise
        resumable = result is not UNSET and boundary != 'collective'
        state.fail(error, boundary, resumable=resumable)
        if not resumable:
            raise
        return result


def settle_group(states, recover, *, expected_identities=None):
    """Run only at the all-rank control boundary, after the model step returned.

    recover performs the existing drain/restore/zero/canary protocol for EVERY
    rank. No flag here causes a copy, invents consumption, or grants acceptance.
    """
    if not states or sorted(s.rank for s in states) != list(range(len(states))):
        raise ValueError('FAILURE_GROUP_ALL_RANKS_REQUIRED')
    identities = {s.rank: (s.owner, s.generation) for s in states}
    if expected_identities is None:
        if len(set(identities.values())) != 1:
            raise ValueError('FAILURE_GROUP_OWNER_GENERATION_MISMATCH')
    elif identities != expected_identities:
        raise ValueError('FAILURE_GROUP_OWNER_GENERATION_MISMATCH')
    if not any(s.first_failure for s in states):
        return [s.snapshot() for s in states]
    unsafe = any(s.classification == 'C' for s in states)
    unwritten = all(s.writes_accounted and not s.writes for s in states)
    proofs = []
    # Even A requires ordinary cleanup before another owner may proceed.
    try:
        proofs = recover([s.snapshot() for s in states])
        complete = (isinstance(proofs, list) and len(proofs) == len(states)
            and sorted(p.get('rank', -1) for p in proofs) == list(range(len(states)))
            and all((p.get('owner'), p.get('generation')) == identities[p['rank']]
                and all(p.get(k) is True for k in
                        ('drained','bytes_restored','resources_zero','canary_exact')) for p in proofs))
    except Exception as error:
        complete = False
        proofs = [dict(recovery_error=repr(error))]
    classification = 'C' if unsafe or not complete else 'A' if unwritten else 'B'
    for state in states:
        state.classification = classification
        state.recovery = dict(proofs=deepcopy(proofs), item_status='FAILED')
    return [s.snapshot() for s in states]


class InferenceGate:
    """Deployment ingress state. Install before accepting ordinary requests."""
    def __init__(self):
        self.rows = []

    def update(self, rows):
        if not rows or sorted(r.get('rank', -1) for r in rows) != list(range(len(rows))):
            raise ValueError('READINESS_ALL_RANKS_REQUIRED')
        if any(type(r.get('recovery_required')) is not bool
               or type(r.get('inference_allowed')) is not bool
               or r['recovery_required'] == r['inference_allowed'] for r in rows):
            raise ValueError('READINESS_EXPLICIT_CONSISTENT_STATE_REQUIRED')
        self.rows = deepcopy(rows)

    def status(self):
        blocked = not self.rows or any(r['recovery_required'] for r in self.rows)
        return dict(ready=not blocked, recovery_required=blocked,
            http_status=503 if blocked else 200, ranks=deepcopy(self.rows))

    def require_inference(self):
        if not self.status()['ready']:
            raise RuntimeError('PRODUCT_RECOVERY_REQUIRED_INFERENCE_REFUSED')

    def require_enable(self):
        if not self.status()['ready']:
            raise RuntimeError('PRODUCT_RECOVERY_REQUIRED_ENABLE_REFUSED')


class HookBoundarySet:
    """Wrap only newly installed, owned hooks; never touch existing observers."""
    def __init__(self, model, state):
        self.state = state
        self.modules = list(model.modules())
        self.before = {id(m): (set(m._forward_pre_hooks), set(m._forward_hooks)) for m in self.modules}
        self.installed = []

    def protect(self):
        for module in self.modules:
            pre, post = self.before[id(module)]
            for key in set(module._forward_pre_hooks) - pre:
                old = module._forward_pre_hooks[key]
                wrapped = pre_hook(old, with_kwargs=key in module._forward_pre_hooks_with_kwargs, state=self.state)
                module._forward_pre_hooks[key] = wrapped
                self.installed.append((module, 'pre', key, wrapped))
            for key in set(module._forward_hooks) - post:
                old = module._forward_hooks[key]
                wrapped = post_hook(old, with_kwargs=key in module._forward_hooks_with_kwargs, state=self.state)
                module._forward_hooks[key] = wrapped
                self.installed.append((module, 'post', key, wrapped))
        return self

    def snapshot(self):
        return dict(boundaries=[dict(kind=kind, hook_id=key) for _,kind,key,_ in self.installed],
                    failure=self.state.snapshot())


def record_write_submission(leases, token):
    state = current()
    held = getattr(leases, '_failure_state', None)
    if state is not None and held is not None and state is not held:
        raise RuntimeError('WRITE_LEDGER_CONTEXT_CHANGED')
    state = state or held
    if state is None:
        return None
    owner = getattr(leases, 'owner_text', getattr(leases, 'owner', None))
    if (owner, leases.generation) != (state.owner, state.generation):
        raise RuntimeError('WRITE_LEDGER_OWNER_GENERATION_MISMATCH')
    key = str(id(leases)) + ':' + str(token)
    state.begin_write(key)
    return state, key


def record_write_completion(ticket):
    if ticket is not None:
        ticket[0].complete_write(ticket[1])
