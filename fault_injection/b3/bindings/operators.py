"""Resolve a dispatcher identity without modifying an instrumented packet."""
import inspect
import torch


def resolve_operator(op, qualified, *, reviewed=()):
    """Accept a native overload, its packet, or an explicitly attested wrapper.

    The dispatcher schema is independent of Python's monkey-patched namespace.
    An arbitrary callable with a plausible __name__ is never sufficient.
    """
    try:
        schema = torch._C._dispatch_find_schema_or_throw(qualified, '').schema()
    except (RuntimeError, TypeError) as exc:
        raise ValueError('OPERATOR_SCHEMA_MISSING:' + qualified) from exc
    overload = torch._ops.OpOverload
    packet = torch._ops.OpOverloadPacket
    seen = set()
    for _ in range(6):
        if id(op) in seen:
            break
        seen.add(id(op))
        if isinstance(op, overload):
            if op._schema == schema and op._schema.name == qualified and not op._schema.overload_name:
                return op
            break
        if isinstance(op, packet):
            # Do not synthesize attributes on a packet or on a probe wrapper.
            op = getattr(op, 'default', None)
            if not isinstance(op, overload):
                break
            continue
        inner = getattr(op, 'default', None)
        if isinstance(inner, overload):
            op = inner
            continue
        original = next((v for k, v in reviewed if k is op), None)
        if original is None:
            # Only follow a transparent msProbe wrapper to its real native operand.
            module = getattr(type(op), '__module__', '')
            if inspect.isfunction(op):
                module = op.__globals__.get('__name__', '')
            if module.split('.')[0] != 'msprobe':
                break
            original = next((getattr(op, k, None) for k in
                             ('__wrapped__', 'original_func', 'org_func', 'original', '_original_func')
                             if isinstance(getattr(op, k, None), (packet, overload))), None)
        if original is None:
            break
        op = original
    raise ValueError('OPERATOR_IDENTITY:' + qualified)
