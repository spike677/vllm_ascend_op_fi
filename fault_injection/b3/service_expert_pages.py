"""Bounded per-layer receipt pages for a single activation and rank."""

PAGE_BYTES = 3 << 20
# 80-step, 40-layer replay needs up to 22 MiB on one contributor.
# Keep a separate aggregate cap in addition to the page count: layers
# are indivisible so the last few bytes of each page can remain unused.
MAX_PAGES = 10
MAX_WIRE = 24 << 20


def partition(frames):
    """Offsets after the final layer in each page. Never split a layer."""
    ends = []
    used = total = 0
    for index, frame in enumerate(frames):
        data = frame['data']
        if type(data) is not str or not data.isascii() or not 0 < len(data) <= PAGE_BYTES:
            raise ValueError('EP_PAGE_DATA')
        if used + len(data) > PAGE_BYTES:
            ends.append(index)
            used = 0
        used += len(data)
        total += len(data)
    ends.append(len(frames))
    if not used or len(ends) > MAX_PAGES or total > MAX_WIRE:
        raise ValueError('EP_PAGE_BUDGET')
    return ends
