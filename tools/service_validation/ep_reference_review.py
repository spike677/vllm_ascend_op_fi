"""Join the V1 W4 routed trace with matching shared reads and boot identities."""
from collections import Counter

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_storage import footprint, field_kind
from fault_injection.b3.service_moe_sources import SOURCES
from fault_injection.b3.service_v41_text import MODEL, SOURCES as V41
from fault_injection.b3.service_reader_bindings import GMM, GMM_GATE
from fault_injection.b3.service_snapshot_budget import OBJECT
from .dedicated_review import require


def w4_sources():
    # This stack shares its MoE source catalogue with the W8 runner.
    other='vllm_ascend.quantization.methods.w8a8.w8a8_dynamic'
    return {k:v for k,v in SOURCES['v41'].items() if k!=other} | {MODEL:V41[MODEL]}


def check_size(facts):
    records=[]
    for block in facts['layout']:
        layer=block['layer']
        for key,v in block['fields'].items():
            kind=field_kind(key)
            require(kind==v['kind'] and v['exceeds_object'] is
                    (kind in OBJECT and v['bytes']>OBJECT[kind]),'INVENTORY_FIELD')
            records.append((layer,key,v['storage'],v['bytes'],v['dtype'],v['offset']))
    calculated=footprint(records)
    require(all(facts[key]==value for key,value in calculated.items())
            and not facts['unresolved'] and facts['layers']==[s['layer'] for s in facts['layout']]
            and len(set(facts['layers']))==len(facts['layers']),'INVENTORY_TOTAL')
    return {key:facts[key] for key in ('weight','weight_scale','fields','shared_backings')}


def verify_order(edge):
    ids=edge['ids']
    width=edge['k']
    low=edge['start']
    high=edge['stop']
    count=edge['rows']
    require(len(ids)==count>0 and all(len(row)==len(set(row))==width for row in ids)
            and 0<=low<high<=edge['experts'] and len(edge['expanded'])==count*width
            and all(0<=e<edge['experts'] for row in ids for e in row),'GATHER_SHAPE')
    order={}
    for row,selected in enumerate(ids):
        for choice,expert in enumerate(selected):
            if low<=expert<high:
                pos=abs(edge['expanded'][row*width+choice])
                require(pos not in order,'GATHER_DUPLICATE')
                order[pos]=(expert,row,choice)
    require(set(order)==set(range(edge['local_pairs'])),'GATHER_GAP')
    actual=[order[i] for i in range(len(order))]
    counts=Counter(e for e,_,_ in actual)
    require([e for e,_,_ in actual]==sorted(e for e,_,_ in actual) and
            edge['sizes']==[counts[e] for e in range(low,high)] and
            fingerprint([(r,c) for _,r,c in actual])==edge['order'],'GATHER_ORDER')
    return len(actual)


def reconcile(reports,members):
    require([x['rank'] for x in reports]==members and len(set(members))==len(members)>1 and
            len({x['boot'] for x in reports})==len(members),'REFERENCE_GROUP')
    stamps=[x['routed'] for x in reports]
    sizes=[check_size(r['storage']) for r in stamps]
    require(all(x['complete'] and x['failure'] is None and x['sources']==w4_sources() and
                x['rows']==r['rows'] and len(x['reads'])==len(r['reads'])>0
                for r,x in zip(reports,stamps,strict=True)),'REFERENCE_INCOMPLETE')
    groups=[]
    for i,edges in enumerate(zip(*(s['reads'] for s in stamps),strict=True)):
        ref=edges[0]
        for rank,edge in enumerate(edges):
            shared=reports[rank]['reads'][i]
            require(all(edge[k]==ref[k] for k in ('rows','experts','ids','k','logical','physical'))
                    and edge['logical']==shared['logical'] and edge['rows']==shared['rows']
                    and edge['physical'] in stamps[rank]['storage']['layers']
                    and edge['readers']==[GMM_GATE,GMM,'npu_moe_token_unpermute','token_combine','finalize']
                    and edge['dispatcher']=='TokenDispatcherWithAllGather','REFERENCE_MISMATCH')
        require([e for edge in edges for e in range(edge['start'],edge['stop'])]==
                list(range(ref['experts'])),'REFERENCE_OWNER')
        local=[verify_order(e) for e in edges]
        require(sum(local)==ref['k']*ref['rows'],'REFERENCE_COVERAGE')
        groups.append(dict(logical=ref['logical'],physical=ref['physical'],
            shared_physical=reports[0]['reads'][i]['physical'],rows=ref['rows'],pairs=local,
            direct_add=[r['direct_add_operand'] for r in edges],
            invalid_probs=[r['invalid_probs'] for r in edges]))
    return dict(layers=groups,sizes=sizes,ordered_members=members,
                grant=False,qualification_granted=False,injections=0)
