"""D032 row 41. Evidence for the fresh decode value, after write and before read."""
import hashlib

from service_recovery20 import check
from role_review24 import sha


def contract(recipe,joint):
    check(recipe['role']=='main_cache' and recipe['mode']=='tail_column' and
          recipe['name']=='b3.row41.kv_tail_corruption' and recipe['row']==41 and
          recipe['gain']==32 and recipe['consumer']==('npu_sparse_flash_mla' if joint else
          'generic_block_sparse_attention') and
          recipe['semantic_version']==('3.1.0' if joint else '3.0.0'),'TAIL_CONTRACT')


def counters(delta):
    rows=delta['read_tail']
    check(delta['restored_tail']==rows==delta['changed'] and 0<rows<=delta['writers'] and
          rows<=delta['changed_features'] and
          ('current_visible' not in delta or rows<=delta['current_visible']),'TAIL_RESTORED_COUNT')


def edge(x,gain,joint,layout=None):
    quantities=('page','query','offset','position','heads','features','width','changed')
    check(all(type(x[k]) is int for k in quantities) and
          x['page']>0 and x['query']>=0 and x['position']>=0 and
          x['offset']==x['position']%128 and 0<gain==x['width']<x['features'] and
          0<x['heads']<=1024 and 0<x['changed']<=gain*x['heads'],'TAIL_SLOT')
    if layout is not None:
        check(x['page']<layout[0] and list(layout[1:])==[128,x['heads'],x['features']],'TAIL_LAYOUT')
    check(sha(x['published']) and x['published']==x['before']==x['restored'] and
          sha(x['during']) and x['during']!=x['before'] and
          sha(x['original_prefix']) and x['original_prefix']==x['preserved'] and
          x['zeroed']==hashlib.sha256(bytes(2*x['heads']*gain)).hexdigest(),'TAIL_BYTES')
    if joint:
        check(x['key'] is None and 'key_after' not in x and x['heads']==1 and
              x['features']==512,'TAIL_JOINT')
    else:
        check(sha(x['key']) and x['key']==x['key_after'],'TAIL_K_UNCHANGED')


def reads(items,limit,gain,joint,layout=None):
    check(0<len(items)<=limit and len({x['query'] for x in items})==
          len({x['page'] for x in items})==len(items),'TAIL_DUPLICATE')
    for item in items:
        edge(item,gain,joint,layout)
    return sum(x['changed'] for x in items)
