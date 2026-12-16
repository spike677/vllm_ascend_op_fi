"""Validate the terminal decoder's token axis before touching a private feature."""
import torch

from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import require


def terminal_rows(frame, replay, actual):
    """Return scheduled tails, compacted rows and their original positions.

    PCP, speculative sequences and sequence-parallel token axes are excluded at
    admission. A shorter replay must retain a contiguous suffix of each sequence.
    """
    total = sum(frame[1].values())
    spans = local_spans(*frame, total)
    require(type(actual) is int and actual >= len(spans)
            and spans[0].start == 0 and spans[-1].stop == total
            and all(a.stop == b.start for a,b in zip(spans,spans[1:])),
            'NONFINITE_TAIL_FRAME')
    original = tuple(t.stop - 1 for t in spans)
    if replay is None or replay.rows is None:
        require(actual >= total, 'NONFINITE_MISSING_REPLAY')
        return original, original, total
    rows = replay.rows
    size = replay.num_actual_rows
    require(replay.sequence_parallel is False and replay.num_padded_rows is None
            and isinstance(rows,torch.Tensor) and rows.dtype in (torch.int32, torch.int64)
            and rows.shape == (actual,) and type(size) is int and len(spans) <= size <= actual,
            'NONFINITE_REPLAY_METADATA')
    # A padded index can repeat a real source. It is never a valid tail.
    mapping = rows[:size].detach().cpu().tolist()
    targets = []
    start = 0
    for span in spans:
        require(start < size and span.start <= mapping[start] < span.stop, 'NONFINITE_REPLAY_OWNER')
        end = start + span.stop - mapping[start]
        require(end <= size and mapping[start:end] == list(range(mapping[start],span.stop)),
                'NONFINITE_REPLAY_SUFFIX')
        targets.append(end-1)
        start = end
    require(start == size, 'NONFINITE_REPLAY_EXTRA')
    return tuple(targets), original, size
