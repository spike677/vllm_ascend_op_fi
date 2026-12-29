"""Reconcile two source schedulers and two destination experts on one API.

The controller proves storage recovery. This replay verifies a separate
question: which observed grouped reads actually served active origins?
"""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from fault_injection.b3.service_expert_join import summarize
from tools.service_validation.dedicated_review import require


def count_routes(items,group,placement,k):
    """Independent of the dispatch sorter. No local-request proxy at a destination."""
    slots={e:rank for rank,owned in zip(placement.members,placement.slots,strict=True)
           for e in owned}
    require(len(slots)==sum(map(len,placement.slots)) and
            placement.physical_to_logical==tuple(range(len(slots))),'EP_ROSTER')
    traffic=Counter()
    idle=Counter()
    tokens=Counter()
    seen={r:set() for r in group}
    for rows in zip(*(x['records'] for x in items),strict=True):
        left,right=rows
        require(left['ids']==right['ids'] and left['extent']==right['extent'],'EP_SELECTION')
        width=left['extent']
        active={r for r,x in zip(group,rows) if not x['frame']['dummy']}
        # group is the DP gather order, placement.members is an EP order.
        for i,x in enumerate(rows):
            if group[i] not in active:
                continue
            n=sum(x['frame']['counts'])
            tokens[i]+=n
            for ids in left['ids'][i*width:i*width+n]:
                require(len(set(ids))==k,'EP_FANOUT')
                for e in ids:
                    target=slots[e]
                    traffic[i,target]+=1
                    seen[target].add(e)
                    if target not in active:
                        idle[target]+=1
    require(sum(tokens.values())*k==sum(traffic.values()),'EP_COVERAGE')
    return tokens,traffic,idle,seen


def last_read(previous,final,group,layout,k,*,packet=None):
    """Replay both boundaries. Only a suffix of paired, empty DP steps may differ."""
    def canonical(value):
        # per_engine keys cross a JSON boundary in the archived replies.
        return json.dumps(json.loads(json.dumps(value,allow_nan=False)),sort_keys=True)
    require(len(previous)==len(final)==len(group)==2,'EP_LAST_GROUP')
    for side in (previous,final):
        args=[dict(r,pending_join=True) for r in side]
        if packet is None:
            checked=summarize(args,layout,group,k=k)
        else:
            from fault_injection.b3.service_expert_join import packets
            checked=packets(args,layout,group,k=k,**packet)
        require(canonical(checked)==canonical(side),'EP_LAST_JOIN')
    delta=final[0]['steps']-previous[0]['steps']
    require(delta>=0,'EP_LAST_TRUNCATED')
    derived={'steps','completed_steps','records','orders_sha256','nonbusiness_exceptions','attempts'}
    for before,after in zip(previous,final,strict=True):
        n=before['steps']
        require(canonical(after['records'][:n])==canonical(before['records'])
                and all(r['frame']['dummy'] is True for r in after['records'][n:]),'EP_LAST_READ')
        attempts=before['attempts']
        expected=dict(attempts,attempts=attempts['attempts']+delta,skips=attempts['skips']+delta)
        require(before.keys()==after.keys() and after['attempts']==expected
                and all(after[key]==before[key] for key in before.keys()-derived),'EP_LAST_STATE')
    return delta


def consumption(result,doc,label,contract,dispatch,sites,proofs,owners,layout):
    prior=[[],[]]
    group=owners.members
    require(tuple(owners.tp)==tuple((r,) for r in group) and
            all(x['dispatch']==dispatch for x in sites),'EP_TP1')
    require(all(len(x['records']) for x in [r['value']['report'] for r in
                doc(label+'-query-0')['ranks']]),'EP_NO_STEPS')
    for i,wave in enumerate(result['waves']):
        rows=doc(label+'-query-'+str(i))['ranks']
        items=[x['value']['report'] for x in rows]
        recalculated=summarize([dict(r,pending_join=True) for r in items],
                               layout,group,k=dispatch['k'])
        tokens,traffic,idle,seen=count_routes(items,group,layout,dispatch['k'])
        stats=[]
        for j,(rank,r,rep) in enumerate(zip(group,rows,items,strict=True)):
            recipe=r['value']['recipe']
            plan=dispatch['readers']
            require(recipe['reader_bindings']==plan and recipe['consumer_role']=='quantized_product'
                    and recipe['consumer']==','.join(sorted(set(plan['w13'])|{plan['w2']})),
                    'EP_RECIPE')
            length=len(prior[j])
            require(rep['ticket']==sites[j]['ticket'] and not rep['pending_join'] and
                    not rep['recovery_required'] and rep['records'][:length]==prior[j]
                    and rep['steps']>length,'EP_STEP_SEQUENCE')
            incoming=[traffic[a,rank] for a in range(len(group))]
            checked=recalculated[j]
            require(all(checked[field]==rep[field] for field in (
                        'orders_sha256','attempts','readers','from_peer','remote_to_idle',
                        'active_pairs','experts_seen','active_steps','nonbusiness_exceptions'))
                    and incoming[1-j]==rep['from_peer'] and sum(incoming)==rep['active_pairs']
                    and idle[rank]==rep['remote_to_idle'] and sorted(seen[rank])==rep['experts_seen']
                    and {int(a):c for a,c in rep['per_engine'].items()}==
                        {a:c for a,c in enumerate(incoming) if c},'EP_ROUTED_READ')
            prior[j]=rep['records']
            stats.append(dict(rank=rank,steps=rep['steps'],active_steps=len(rep['active_steps']),
                              active_pairs=rep['active_pairs'],from_engine=incoming,
                              remote_to_idle=idle[rank],experts_seen=rep['experts_seen'],
                              experts_unseen=sorted(set(layout.slots[layout.members.index(rank)])-seen[rank]),
                              ignored=rep['nonbusiness_exceptions'],order_sha256=rep['orders_sha256']))
        wave.update(readers=wave.pop('images'),tokens=[tokens[j] for j in range(len(group))],
                    cumulative_pairs=sum(traffic.values()))
    across=sum(s['from_engine'][1-i] for i,s in enumerate(stats))
    require(across>0 and sum(s['active_pairs'] for s in stats)>0,'EP_NO_PEER')
    result.update(readers=result.pop('images'),scope=dispatch['selection'],version=contract['version'],
                  operands=proofs,distribution=stats,placement=layout.identity,
                  persistent=all(min(w['hits'])>0 for w in result['waves']),
                  change_on_all_paths=all(s['active_pairs'] for s in stats),
                  all_experts_observed=all(not s['experts_unseen'] for s in stats),
                  cross_engine=across,remote_to_idle=sum(idle.values()),
                  mechanism=contract['relation'],unit=contract['unit'],target='w13_weight_scale',
                  opening=doc(label+'-open')['elapsed_seconds'],cleanup=doc(label+'-clean')['elapsed_seconds'],
                  route_review=sha256(Path(__file__).read_bytes()).hexdigest())
    return result


def checkpoint(rows,reference,layout,*,gain):
    """Reconstruct the nine-field readback digest from independent source bytes.

    Layout is the observed, validated EP map. For this deployment the two
    weight descriptors retain their packed byte counts after the int32 view.
    """
    import struct
    from fault_injection.b3.environment import fingerprint
    from fault_injection.b3.service_expert_w13 import FIELD
    require(reference['contiguous'] and reference['tp']==1 and reference['ep']==len(layout.members)
            and reference['experts']==len(layout.physical_to_logical)
            and gain==reference['gain'] and not reference['devices_used'] and
            not reference['actual_reader'] and not reference['qualification_granted'],'EP_REFERENCE')
    proofs=[]
    for rank,src in zip(layout.members,reference['slots'],strict=True):
        site=rows['discovery'][str(rank)]
        dispatch=site['dispatch']
        path,=dispatch['paths']
        require(int(path.split('.mlp.')[0].split('.')[-1])==reference['layer']
                and list(layout.slots[layout.members.index(rank)])==list(range(src['first'],src['stop'])),
                'EP_CHECKPOINT_OWNER')
        ready,=[r for r in rows['drained'] if r['rank']==rank]
        reserved,=[r for r in rows['reserved'] if r['rank']==rank]
        applied,=[r for r in rows['applied'] if r['rank']==rank]
        def physical(n,h,width,packed=False):
            return dict(nbytes=n,backing_bytes=n,element_bytes=width,sha256=h,
                        packed_nz_int32=packed,format=29 if packed else 2,
                        storage_units=n if packed else n//width)
        expected={}
        for field,digest in src['fields'].items():
            size=src['nbytes'][field]
            pack=field.endswith('_weight')
            unit=8 if field.endswith('_weight_scale') else 4
            expected[path+'.'+field]=physical(size,digest,unit,pack)
        width=dispatch['map_element_bytes']
        mapping=site['ownership']['mapping']
        data=struct.pack('<'+('i' if width==4 else 'q')*len(mapping),*mapping)
        expected[path+'.ascend_expert_map']=physical(len(data),sha256(data).hexdigest(),width)
        protected={k:v['sha256'] for k,v in expected.items() if k.endswith(('_offset','.ascend_expert_map'))}
        core={k:v for k,v in expected.items() if k not in protected}
        proof=ready['unmodified']
        require(len(expected)==proof['count']==9 and protected==proof['offsets']
                and fingerprint(core)==proof['quant_sha256'] and fingerprint(expected)==proof['sha256']
                and proof['bytes']==sum(m['nbytes'] for m in expected.values()),'EP_CHECKPOINT_BASE')
        before=ready['undo']['before']
        record=applied['written']['modified']
        target=path+'.'+FIELD
        require(set(before)==set(record)=={target}
                and ready['peak_sha256']==reserved['local_peak_sha256']==src['peak_sha256']
                and ready['domains']==2*(src['stop']-src['first'])
                and before[target]['sha256']==expected[target]['sha256']
                and record[target]['sha256']==src['target_sha256']==reserved['target_sha256']
                and 8*record[target]['elements']==expected[target]['nbytes'],'EP_CHECKPOINT_TARGET')
        proofs.append(dict(rank=rank,first=src['first'],stop=src['stop'],domains=ready['domains'],
                           initial=before[target],changed=record[target],peak_sha256=ready['peak_sha256'],
                           nine_fields=proof['sha256']))
    return proofs
