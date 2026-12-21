"""State-independent CPU controls for a DP2/TP2 AllGather with W13 input quantization.

Source membership, routing, local encoding and ownership are checked by the
installed implementations. Fixtures do not provide a hardware pass or stand
in for a real scheduler, cache lookup, GMM call, cancellation or recovery.
"""
from collections import Counter
import torch
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.quant_squeeze import Squeeze
from fault_injection.b3.service_expert_join import GatherColumns,column_binding,roster,shared_read
from fault_injection.b3.service_expert_packets import Emission,RoutedBatch
from fault_injection.b3.service_projection_grouped import RoutedRows
from fault_injection.b3.service_snapshot_ownership import Owners
from dcatpfi_tools.service_ep_frames import RUNNER


def check(ok,reason):
    if not ok:
        raise ValueError('Q4_SOURCE_CONTROL_'+reason)


def sources(counts):
    # The EP ordering differs from both engine order and world rank order.
    tp=((11,5),(4,12))
    ep=(5,4,12,11)
    group=Owners('fixture',tp,ep,tuple(fingerprint(i) for i in range(4)),
                 (11,5,4,12),(0,1,0,1))
    identities=[]
    records=[]
    for i,rank in enumerate(group.members):
        engine,shard=divmod(i,2)
        sizes=list(counts[engine])
        check(len(sizes)<=32 and all(type(n) is int and n>0 for n in sizes),'REQUEST_LENGTH')
        peers=[team[shard] for team in tp]
        replica=dict(profile='q4',run='fixture',rank=rank,engine=engine,tp=list(tp[engine]),
                     ep=list(ep),dp=peers,world=list(group.world),worker_rank=shard)
        x=dict(rank=rank,boot=group.boots[i],replica=replica,profile='q4',tp=replica['tp'],
               ep=list(ep),capacity=32,runtime=dict(capacity=32,max_batched_tokens=4096))
        identities.append(x)
        slots=[(31-shard-i)%32 for i in range(len(sizes))]
        keys=[fingerprint((engine,index)) for index in range(len(sizes) or 1)]
        n=sum(sizes) or 1
        frame=dict(runner=RUNNER,total=n,counts=sizes or [1],dummy=not sizes,
                   profile=False,slots=slots,requests=keys)
        parts=[fingerprint([origin,shape]) for origin,shape in enumerate(counts)]
        records.append(dict(column_binding=column_binding(x),frame=frame,returned=n,
                            part=parts[engine],parts=parts))
    return group,GatherColumns(group,identities),records


def _permutation(logical,offset):
    # Simulate observed inverse-map slots, including allocated but invalid
    # rows. Reverse token order within each bucket to catch order guesses.
    flat=logical.flatten().tolist()
    indices=sorted((i for i,e in enumerate(flat) if offset<=e<offset+64),
                   key=lambda i:(flat[i],-i))
    locations=torch.zeros_like(logical.flatten())
    for dest,src in enumerate(indices):
        locations[src]=-dest
    counts=Counter(flat[i] for i in indices)
    return locations,torch.tensor([counts[offset+i] for i in range(64)])


def simulate(counts,*,separate=False):
    group,columns,records=sources(counts)
    inputs,column,_=columns.sources(records,group.members)
    extent=max(i['returned'] for i in inputs)
    origins,spans=roster(inputs,column,extent)
    check(len(spans)==sum(map(len,counts)) and spans,'REQUESTS')
    valid=[i for i,x in enumerate(origins) if x is not None]
    # Leave both alignment holes and dummy payloads non-finite.
    x=torch.full((len(origins),4),float('nan'),dtype=torch.bfloat16)
    logical=torch.zeros((len(x),8),dtype=torch.long)
    for row,origin in enumerate(origins):
        logical[row]=torch.arange(8)
        if origin is None:
            continue
        engine,index=origin
        magnitude=(2**(engine*2))*(index+1)
        x[row]=torch.tensor([magnitude*127.,-17.,41.,1.])
        # In the disjoint case a full source has two members, but no
        # destination holds rows from both. W13 still sees the source peak.
        if separate:
            logical[row]+=64*(index%4)
        else:
            logical[row]=torch.tensor([(k%4)*64+(k//4)+2*(index%32) for k in range(8)])
    emitted=[]
    valid_routes=remote=joint=changed=0
    for member in group.members:
        start=group.ep.index(member)*64
        expanded,sizes=_permutation(logical,start)
        routes=RoutedRows.from_dispatch(logical,logical,expanded,sizes,spans,experts=256,
                                        local_start=start,allocation=logical.numel())
        batch=RoutedBatch.from_rows(routes,spans,len(x))
        q=torch.full((batch.total,4),-77,dtype=torch.int8)
        scale=torch.full((batch.total,),float('nan'),dtype=torch.float32)
        for slot,row in zip(batch.slots,batch.origins,strict=True):
            data=x[row].float()
            scale[slot]=data.abs().max()/127
            q[slot]=torch.round(data/scale[slot]).to(torch.int8)
        original=q.clone(),scale.clone().view(torch.int32)
        event=Emission(batch,Squeeze('shared_int8'),x,(q,scale),before_dispatch=True,
                       sources=(spans,origins))
        out,factors=event.pair
        report=event.accept(out,factors)
        check(torch.equal(q,original[0]) and torch.equal(scale.view(torch.int32),original[1]),'SOURCE')
        inactive=sorted(set(range(batch.total))-set(batch.slots))
        check(torch.equal(out[inactive],q[inactive]) and torch.equal(
              factors.view(torch.int32)[inactive],original[1][inactive]),'DUMMY')
        local=Counter()
        for slot,row in zip(batch.slots,batch.origins,strict=True):
            engine=origins[row][0]
            valid_routes+=1
            remote+=int(engine!=columns.engine[member])
            local[engine]+=1
            peak=x[[j for j in valid if origins[j][0]==engine]].float().abs().max()/127
            reference=peak if len(counts[engine])>=2 else scale[slot]
            codes=torch.round(x[row].float()/reference).clamp(-128,127).to(torch.int8)
            check(torch.equal(out[slot],codes) and factors[slot]==reference,'DOMAIN')
        check(all(d['local']==local[d['engine']] for d in report['domains']),'SLOTS')
        joint_here=int(((out!=q).any(1)&(factors.view(torch.int32)!=original[1])).sum())
        check(joint_here==report['codes']+report['scales']-report['changed'],'JOINT')
        joint+=joint_here
        changed+=report['changed']
        emitted.append(dict(reads=[report,dict(reason='FUSED_SOURCE_UNEXPOSED')]))
    shared_read(emitted,sources=inputs)
    check(valid_routes==len(valid)*8,'FANOUT')
    return dict(choices=list(map(len,counts)),valid_tokens=len(valid),routes=valid_routes,
                ignored_source_rows=len(x)-len(valid),remote_routes=remote,
                changed=changed,joint=joint,separate_destinations=separate,
                eligible_engines=[e for e,sizes in enumerate(counts) if len(sizes)>1],
                members_after_tp_dedup=len(spans))


def scenarios():
    cases={
        '1+0':((1,),()), '2+0':((1,1),()), '8+0':((1,)*8,()), '4+4':((1,)*4,(1,)*4),
        '7+1':((1,)*7,(1,)), '1+1':((1,),(1,)), '0+2':((),(1,1)),
        'different_expert_destinations':((1,1),()), 'different_prefill_and_decode':((7,1),(3,)),
        'one_choice_many_tokens':((9,),()), 'remaining_after_cancel':((1,),()),
        'cold_uncached_rows':((64,64),(64,)), 'warm_missing_suffix_only':((1,1),(1,)),
        'split_wave_1':((1,),()), 'split_wave_2':((),(1,)),
        'two_steps_different_sources':((1,),(1,1)),
        'full_capacity':((1,)*32,(1,)*32),
    }
    results={key:simulate(shape,separate=key=='different_expert_destinations')
             for key,shape in cases.items()}
    for key,data in results.items():
        check(bool(data['joint'])==bool(data['eligible_engines']),key)
        if not data['eligible_engines']:
            check(data['changed']==0,key)
    return dict(kind='cpu_source_operands',cases=results,devices_used=False,
                qualification_granted=False,real_scheduler=False,real_gmm=False,
                async_or_cancel_proven=False,cache_hit_proven=False)
