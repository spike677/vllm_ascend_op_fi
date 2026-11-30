"""Explicit local split-K arithmetic; not a replay of a compiler fusion pass."""
import torch


def operands(q, w, ps, ws):
    if (q.dtype != torch.int8 or w.dtype != torch.int8 or q.ndim != 2
            or w.ndim != 2 or q.shape[1] != w.shape[0]
            or ps.shape != (q.shape[0],) or ws.numel() != w.shape[1]
            or len({q.device, w.device, ps.device, ws.device}) != 1):
        raise ValueError('QUANT_CALL_OPERANDS_UNSUPPORTED')
    if not all(t.is_floating_point() and torch.isfinite(t).all().item()
               and (t > 0).all().item() for t in (ps, ws)):
        raise ValueError('QUANT_CALL_POSITIVE_FINITE_SCALES_REQUIRED')


def reference(q, w, ps, ws):
    operands(q, w, ps, ws)
    return (q.float() @ w.float()) * ps.float()[:, None] * ws.float().reshape(1, -1)


def partition_order(splits, order):
    if type(splits) is not int or splits < 1:
        raise ValueError('SPLITK_POSITIVE_SPLITS_REQUIRED')
    if order == 'reverse':
        return tuple(reversed(range(splits)))
    if order == 'interleaved':
        return tuple(range(0, splits, 2)) + tuple(range(1, splits, 2))
    raise ValueError('SPLITK_UNKNOWN_ORDER')


def splitk_cast(q, w, ps, ws, *, splits=4, partial_dtype='fp16',
                order='reverse', output_dtype=torch.float32):
    operands(q, w, ps, ws)
    sequence = partition_order(splits, order)
    if splits > q.shape[1] or partial_dtype not in ('fp16', 'fp32'):
        raise ValueError('SPLITK_PARTITION_OR_DTYPE_UNSUPPORTED')
    dtype = {'fp16': torch.float16, 'fp32': torch.float32}[partial_dtype]
    total = torch.zeros((q.shape[0], w.shape[1]), dtype=torch.float32, device=q.device)
    # Every K index occurs exactly once, including a non-divisible tail.
    for block in sequence:
        start, stop = block * q.shape[1] // splits, (block + 1) * q.shape[1] // splits
        part = (q[:, start:stop].float() @ w[start:stop].float())
        part = part * ps.float()[:, None] * ws.float().reshape(1, -1)
        total.add_(part.to(dtype).float())
    return total.to(output_dtype)


def relative_max_error(actual, expected):
    """max(abs(actual-reference)) / max(abs(reference)); not per-element relative error."""
    delta = (actual.float() - expected.float()).abs().max().item()
    scale = expected.float().abs().max().item()
    return delta / scale if scale else (0.0 if delta == 0 else float('inf'))
