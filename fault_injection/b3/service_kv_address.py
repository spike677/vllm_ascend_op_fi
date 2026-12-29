"""Row 40: misaddress one complete cache row, with a proven, distinct seed.

The adapter establishes ownership, visibility, generation and alias freedom.
Both split and joint caches supply a tuple of the actual address components.
Only the physical writer may redirect the new operand.
"""
from .quant_squeeze_v2 import require
from .service_alias import equal_bits


def adjacent_write(history, previous, current, *, source, destination, seed, page_size):
    """Return the wrong address only if the three-row control is discriminating."""
    require(type(page_size) is int and page_size > 2
            and all(type(slot) is int and slot >= 0 for slot in (source, destination, seed))
            and seed + 1 == destination == source - 1
            and seed // page_size == source // page_size and source % page_size < page_size - 1,
            'KV_ADDRESS_GEOMETRY')
    require(len(history) == len(previous) == len(current) > 0, 'KV_ADDRESS_COMPONENTS')
    for a,b,c in zip(history,previous,current,strict=True):
        require(a.shape == b.shape == c.shape and a.device == b.device == c.device
                and a.dtype == b.dtype == c.dtype and a.numel() > 0, 'KV_ADDRESS_GEOMETRY')
    # The seed must not reduce this case to a swap. An identical incoming
    # pair would make loss of the source or the destination indistinguishable.
    for x,y in ((history, previous), (history, current), (previous, current)):
        if all(equal_bits(a,b) for a,b in zip(x,y,strict=True)):
            return None
    return destination
