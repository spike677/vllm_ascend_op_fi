"""Reject overlapping outstanding KV leases, including aliased cache views."""

def regions(cache, slots):
    size=cache.element_size();width=cache.shape[2]*cache.shape[3]*size
    base=cache.untyped_storage().data_ptr()+cache.storage_offset()*size
    spans=sorted((base+(slot//cache.shape[1]*cache.stride(0)+slot%cache.shape[1]*cache.stride(1))*size,
                  width) for slot in slots)
    return [(start,start+width) for start,width in spans]


def overlaps(left,right):
    i=j=0
    while i<len(left) and j<len(right):
        a,b=left[i];c,d=right[j]
        if a<d and c<b:return True
        if b<=c:i+=1
        else:j+=1
    return False


def check(entries,key,cache,slots):
    current=regions(cache,slots)
    for old_key,entry in entries.items():
        if old_key==key or entry['cache'].device!=cache.device:continue
        if overlaps(current,regions(entry['cache'],entry['slots'])):
            raise ValueError('B3_KV_OUTSTANDING_SLOT_OWNERSHIP_CONFLICT')
