"""Pure checks over observed Engine tickets, writer slots and local head ownership.

These helpers do not discover topology, grant bindings or authorize a write.
Inputs must be collected by the in-process adapter from the actual objects.
"""
from .foundation_binding import require
from .environment import fingerprint


def positive(value):
    return type(value) is int and value > 0


def slot_map(notice, site, cache_shape, slots, block_table, sequence_length):
    require(type(notice) is dict and type(notice.get('request_id')) is str and notice['request_id']
        and type(notice.get('request_generation')) is str and notice['request_generation'], 'KV_SLOT_REQUEST_TICKET')
    require(type(site) is str and site in notice.get('full_attention_layers', []), 'KV_SLOT_LAYER_NOT_OWNED')
    require(type(cache_shape) in (tuple,list) and len(cache_shape)==4
        and all(positive(v) for v in cache_shape), 'KV_SLOT_CACHE_LAYOUT')
    blocks,block_size,heads,width=cache_shape
    allocation=notice.get('allocation_block_size')
    require(positive(allocation) and allocation>=block_size and allocation%block_size==0,
        'KV_SLOT_BLOCK_LAYOUT')
    split=allocation//block_size
    group=notice.get('group_id')
    require(type(group) is int and group>=0, 'KV_SLOT_GROUP')
    pages=notice.get('pages')
    require(type(pages) is list and pages and all(type(p) is list and len(p)==2
        and all(type(v) is int and v>=0 for v in p) for p in pages)
        and len({tuple(p) for p in pages})==len(pages), 'KV_SLOT_PAGE_SET')
    owned=[page for gid,page in pages if gid==group]
    require(owned and all((page+1)*split<=blocks for page in owned), 'KV_SLOT_PAGE_BOUNDS')
    start,count=notice.get('token_start'),notice.get('token_count')
    require(type(start) is int and start>=0 and positive(count), 'KV_SLOT_VALID_TOKEN_RANGE')
    require(type(sequence_length) is int and sequence_length==start+count, 'KV_SLOT_SEQUENCE_LENGTH')
    # Engine owns physical allocation pages. The backend block table expands
    # each page into consecutive kernel blocks, as observed in BlockTable.
    logical=[page*split+i for page in owned for i in range(split)]
    required=(sequence_length+block_size-1)//block_size
    require(required<=len(logical) and type(block_table) is list and len(block_table)>=required
        and all(type(v) is int for v in block_table)
        and block_table[:required]==logical[:required], 'KV_SLOT_ACTUAL_BLOCK_TABLE')
    expected=[owned[pos//allocation]*allocation+pos%allocation for pos in range(start,start+count)]
    require(type(slots) is list and all(type(v) is int for v in slots) and slots==expected,
        'KV_SLOT_WRITER_MAPPING')
    proof=dict(request_id=notice['request_id'],generation=notice['request_generation'],site=site,
        group=group,token_start=start,token_count=count,slots=slots,pages=owned,
        local_heads=heads,head_width=width,cache_shape=list(cache_shape),
        allocation_block_size=allocation,kernel_block_size=block_size,
        blocks_per_allocation=split,logical_pages=logical)
    return dict(proof,sha256=fingerprint(proof),qualification_granted=False)


def head_ownership(members, total_heads, head_width, observations):
    require(type(members) is tuple and members and all(type(r) is int and r>=0 for r in members)
        and len(set(members))==len(members), 'KV_HEAD_ACTUAL_MEMBERS')
    require(positive(total_heads) and positive(head_width), 'KV_HEAD_GLOBAL_GEOMETRY')
    require(type(observations) is list and len(observations)==len(members)
        and all(type(r) is dict and type(r.get('rank')) is int for r in observations)
        and {r['rank'] for r in observations}==set(members), 'KV_HEAD_ALL_RANKS')
    owners={h:[] for h in range(total_heads)}
    for row in observations:
        ids=row.get('head_ids');shape=row.get('cache_shape')
        require(type(ids) is list and ids and all(type(h) is int and 0<=h<total_heads for h in ids)
            and len(set(ids))==len(ids), 'KV_HEAD_EXPLICIT_IDS')
        require(type(shape) in (list,tuple) and len(shape)==4 and all(positive(v) for v in shape)
            and list(shape[2:])==[len(ids),head_width], 'KV_HEAD_LOCAL_CACHE_GEOMETRY')
        require(row.get('source_observed') is True and positive(row.get('replication')),
            'KV_HEAD_SHARD_SOURCE_REQUIRED')
        for h in ids:owners[h].append(row['rank'])
    require(all(owners.values()), 'KV_HEAD_COVERAGE_GAP')
    for row in observations:
        require(all(len(owners[h])==row['replication'] for h in row['head_ids']), 'KV_HEAD_REPLICATION_MISMATCH')
    proof=dict(members=list(members),total_heads=total_heads,head_width=head_width,
        owners={str(h):sorted(ranks) for h,ranks in owners.items()})
    return dict(proof,sha256=fingerprint(proof),qualification_granted=False)
