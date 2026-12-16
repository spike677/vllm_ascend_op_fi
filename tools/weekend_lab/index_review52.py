"""Compare V4.1 index witnesses on the *same* sequence, forward and rank.

This is an offline check of operands at op boundaries, not a model simulator.
No inference result, hook count or occupancy claim stands in for selected IDs.
"""
import hashlib
import json


def require(condition, code):
    if not condition:
        raise ValueError(code)


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def sha(s):
    return type(s) is str and len(s)==64 and all(c in '0123456789abcdef' for c in s)


def row_proof(position, ratio, topk, raw, prepared, mla, length=None):
    """Check the actual raw QLI output, sort/filter result and padded MLA operand."""
    require(type(position) is int and position>=0 and type(ratio) is int and ratio in (1,2)
            and type(topk) is int and 0<topk<=2048, 'INDEX_POSITION')
    require(all(type(v) is list and all(type(i) is int for i in v) for v in (raw,prepared,mla))
            and 0<len(raw)==len(prepared)<=topk==len(mla), 'INDEX_WIDTH')
    visible=(position+1)//ratio
    expected=sorted(i for i in raw if 0<=i<visible)
    n=len(expected)
    require(prepared==expected+[-1]*(len(raw)-n), 'INDEX_FILTER')
    require(length is None or type(length) is int and length==n, 'INDEX_LENGTH')
    require(mla==expected+[-1]*(topk-n), 'INDEX_CONSUMER')
    unique=sorted(set(expected))
    return dict(visible=visible,topk=topk,valid=n,distinct=len(unique),duplicates=n-len(unique),
                unselected=visible-len(unique),over_topk=visible>topk,
                full_set=len(unique)==visible,raw=digest(raw),ordered=digest(prepared),
                ids=unique,operand=digest(mla))


def page_coordinates(ids, table, page_size, page_count):
    """Use the actual compressed block table, never the SWA replay table."""
    require(type(page_size) is int and page_size>0 and type(page_count) is int and page_count>0
            and type(table) is list and all(type(i) is int and i>=0 for i in ids),'INDEX_PAGE')
    slots=[]
    for i in ids:
        k,offset=divmod(i,page_size)
        require(k<len(table) and type(table[k]) is int and 0<table[k]<page_count,'INDEX_PAGE')
        slots.append([table[k],offset])
    require(len(set(map(tuple,slots)))==len(set(ids)), 'INDEX_ALIAS')
    return slots


def selection_change(base, work):
    require((base['visible'],base['topk'])==(work['visible'],work['topk']), 'INDEX_VISIBILITY')
    x,y=set(base['ids']),set(work['ids'])
    return dict(added=sorted(y-x),removed=sorted(x-y),set_changed=x!=y,
                raw_changed=base['raw']!=work['raw'],mla_ids_changed=base['operand']!=work['operand'],
                sorted_out=base['raw']!=work['raw'] and base['operand']==work['operand'],
                all_visible=base['full_set'] and work['full_set'])


def waves(small, *, shared):
    """Same 1536-token sequence for every recipe. Keep its short prefix as control."""
    require(len(small)>=2 and len(small[0])==64 and 0<len(small[1])<=64
            and all(type(x) is int and x>=0 for row in small[:2] for x in row),'INDEX_SEED')
    first=list(small[0])+list(range(201,201+1536-64))
    peer=list(small[1])
    result=[]
    for n in (64,1024,1025,1026,1536,64):
        result.append([first[:n],peer[:]] if shared else [first[:n]])
    return result

# Reader comparisons are by the real sequence, never by the physical batch offset.
OPERANDS=('qmm_codes','qmm_scales','weight','weight_scale','qmm_output','query','query_scale',
          'index_weights','qli_keys','qli_scales','selected_kv','mla_q','mla_output')


def validate(row):
    require(all(sha(row[k]) for k in ('prefix','deployment','software','topology',*OPERANDS)),
            'INDEX_IDENTITY')
    require(all(type(row[k]) is int and row[k]>=0 for k in
                ('position','span_start','span_end','rank','layer','batch','forward','choice'))
            and row['span_start']<=row['position']<row['span_end']
            and row['forward'] and row['batch']>0,'INDEX_SPAN')
    require(type(row['members']) is list and row['batch']==len(row['members']) and
            all(sha(k) for k in row['members']) and len(set(row['members']))==row['batch']
            and row['prefix'] in row['members'], 'INDEX_DISTINCT_MEMBERS')
    proof=row_proof(row['position'],row['ratio'],row['topk'],row['raw'],
                    row['prepared'],row['mla'],row.get('length'))
    require(row['end_cmp']==row['span_end']//row['ratio'] and
            row['residual']==row['span_end']%row['ratio'], 'INDEX_END')
    slots=page_coordinates(proof['ids'],row['cmp_table'],row['page_size'],row['page_count'])
    require(row['selected_slots']==slots and row['qli_consumed'] is True and
            row['mla_consumed'] is True,'INDEX_READER')
    return proof


def contrast(before, work, restored, *, shared=False, previous=False):
    """No causality inference from different prefill layouts or decode prefixes."""
    proofs=[validate(row) for row in (before,work,restored)]
    for field in ('deployment','software','topology','rank','layer','prefix','position',
                  'choice','case','forward','ratio','topk','span_start','span_end'):
        require(before[field]==work[field]==restored[field], 'INDEX_INCOMPARABLE_'+field.upper())
    require(before['phase']=='off' and work['phase']=='on' and restored['phase']=='restored',
            'INDEX_PHASE')
    require(before['variant']==work['variant']==restored['variant'],'INDEX_VARIANT')
    valid=work['span_end']-work['span_start']
    at_end=work['position']==work['span_end']-1
    trigger=(not shared or work['batch']>=2) and (not previous or valid>=2 and at_end)
    def diff(other):
        return [k for k in OPERANDS if other[k]!=before[k]]
    same_batch=(before['batch']==work['batch']==restored['batch'] and
                before['members']==work['members']==restored['members'])
    return dict(visible=proofs[1]['visible'],over_topk=proofs[1]['over_topk'],
                valid=proofs[1]['valid'],duplicates=proofs[1]['duplicates'],
                trigger_eligible=trigger,same_batch=same_batch,terminal=at_end,
                selected=selection_change(proofs[0],proofs[1]),changed=diff(work),
                off_again=selection_change(proofs[0],proofs[2]),post_clean=diff(restored),
                proves_recovery=False,proves_injection=False)
