"""Check one completed EP dispatch using observed source and return maps.

The verification runs after a step. It performs no collectives. All member
sequences are ordered. An EP rank is not a Worker ordinal or an engine ID.
Only the reviewed static whole-expert placement has an inverse here.
"""
from collections import Counter

from .environment import fingerprint
from .service_expert_ownership import natural, require, operand_slots, slot_coverage


def _permutation(index, inverse_read, n):
    """Both observations use input index -> output position, not sorted IDs."""
    require(type(index) in (list,tuple) and len(index)==n and all(map(natural,index))
            and set(index)==set(range(n)) and fingerprint(index)==fingerprint(inverse_read),
            'EP_REVERSE_PERMUTATION')
    return index


def _counts(values,n):
    require(type(values) in (list,tuple) and len(values)==n and all(map(natural,values)),
            'EP_PHYSICAL_COUNTS')
    return tuple(values)


def _digest(d):
    return type(d) is str and len(d)==64 and all(c in '0123456789abcdef' for c in d)


def _source(tp,by_rank):
    """A scheduler receipt describes the whole local batch before TP slicing.

    Each nonempty entry is (request incarnation, choice, absolute position,
    FP gate-row digest). Physical padding or a placeholder has no origin.
    """
    frames={}
    assigned={}
    for dp,group in enumerate(tp):
        source=by_rank[group[0]]['source']
        require(type(source) in (list,tuple)
                and all(fingerprint(by_rank[r]['source'])==fingerprint(source)
                        for r in group),'EP_SOURCE_TP_DRIFT')
        tokens=set()
        for i,item in enumerate(source):
            if item is None:
                continue
            key,choice,pos,score=item
            require(_digest(key) and natural(choice) and natural(pos) and _digest(score)
                    and (key,choice,pos) not in tokens,'EP_SCHEDULED_TOKEN')
            require(assigned.setdefault((key,choice),dp)==dp, 'EP_SOURCE_CONFLICT')
            tokens.add((key,choice,pos))
            frames[dp,i]=score
    return frames


def _prepared(record,source,k,count):
    """Use the observed row map. Padding may still have a physical route."""
    vectors=record['prepared']
    active=record['mask']
    require(len(vectors)==len(active)==len(record['ids'])==len(record['physical'])
            and all(type(v) is bool for v in active),'EP_PREPARE_MASK')
    origins=[]
    logical=[]
    for item,selected,physical,enabled in zip(vectors,record['ids'],record['physical'],active,strict=True):
        if item is None:
            origin=None
        else:
            dp,index,score=item
            origin=(dp,index)
            require(natural(dp) and natural(index) and origin in source and enabled
                    and score==source[origin],'EP_PREPARED_SCORES')
        require(len(selected)==k and len(set(selected))==k
                and all(natural(e) and e<count for e in selected)
                and fingerprint(selected)==fingerprint(physical),'EP_SELECTOR_REMAP')
        logical.append(tuple(selected))
        origins.append(origin)
    return origins,logical


def _route_rows(prepared,active):
    origins,ids=prepared
    return [(origin,choice,expert) for origin,row,mask in zip(origins,ids,active,strict=True)
            if mask for choice,expert in enumerate(row)]


def _gather(ep,by_rank,prepared,local):
    """Verify per-owner signed expanded indices and unpermute arguments."""
    ref=fingerprint(prepared[ep[0]])
    result={}
    for i,rank in enumerate(ep):
        rec=by_rank[rank]
        require(fingerprint(prepared[rank])==ref and all(rec['mask']),'EP_GATHER_SELECTORS')
        routes=_route_rows(prepared[rank],rec['mask'])
        selected=[(n,x) for n,x in enumerate(routes) if x[2]//local==i]
        order=rec['expanded']
        require(len(order)==len(routes) and all(type(x) is int for x in order)
                and fingerprint(list(map(abs,order)))==fingerprint(rec['unpermute']),
                'EP_GATHER_INVERSE')
        dest=[None]*len(selected)
        for n,x in selected:
            at=abs(order[n])
            require(at<len(dest) and dest[at] is None,'EP_GATHER_INDEX')
            dest[at]=x
        result[rank]=dest
    return result


def _all_to_all(ep,by_rank,prepared,local):
    """Reconstruct the two real permutations and both split exchanges in EP order."""
    inbox={r:[] for r in ep}
    receives={r:_counts(by_rank[r]['output_splits'],len(ep)) for r in ep}
    for source,rank in enumerate(ep):
        rec=by_rank[rank]
        require(all(rec['mask']),'EP_ALLTOALL_MASK')
        sends=_counts(rec['input_splits'],len(ep))
        require(_counts(rec['combine_recv'],len(ep))==sends
                and _counts(rec['combine_send'],len(ep))==receives[rank],'EP_RETURN_SPLITS')
        routes=_route_rows(prepared[rank],rec['mask'])
        perm=_permutation(rec['local'],rec['unpermute_local'],len(routes))
        ordered=[None]*len(routes)
        for row,dest in zip(routes,perm,strict=True):
            ordered[dest]=row
        require([r[2] for r in ordered]==sorted(r[2] for r in routes),'EP_SEND_ORDER')
        at=0
        for i,(peer,n) in enumerate(zip(ep,sends,strict=True)):
            end=at+n
            require(end<=len(ordered) and receives[peer][source]==n and
                    all(t[2]//local==i for t in ordered[at:end]),'EP_SPLIT_PEER')
            inbox[peer].extend(ordered[at:end])
            at=end
        require(at==len(routes),'EP_LOST_SOURCE')
    result={}
    for rank,rows in inbox.items():
        r=by_rank[rank]
        perm=_permutation(r['global'],r['unpermute_global'],len(rows))
        result[rank]=[None]*len(rows)
        for row,dest in zip(rows,perm,strict=True):
            result[rank][dest]=row
    return result


def _mc2(ep,by_rank,prepared,local):
    """Require a real cross-rank index map or return only bounds on MC2.

    The native receive descriptors are opaque. Their identity, the mask
    and the per-expert counts are necessary but do not give a row order.
    """
    expected={}
    for r in ep:
        item=by_rank[r]
        require(_digest(item['ep_recv']) and item['ep_recv']==item['combine_send']
                and fingerprint(item['mask'])==fingerprint(item['combine_mask']),
                'EP_MC2_RETURN')
        origins,ids=prepared[r]
        for row,enabled in enumerate(item['mask']):
            if enabled:
                for j,expert in enumerate(ids[row]):
                    expected[r,row,j]=(origins[row],j,expert)
    counts=Counter(x[2] for x in expected.values())
    for index,r in enumerate(ep):
        require(_counts(by_rank[r]['counts'],local)==tuple(counts[index*local+i] for i in range(local)),
                'EP_MC2_COUNTS')
    if any(by_rank[r].get('received') is None for r in ep):
        return None
    result={}
    for i,r in enumerate(ep):
        record=by_rank[r]
        returned=record['combine_index']
        require(fingerprint(returned)==fingerprint(record['received']),'EP_MC2_INDEX')
        dest=[]
        for key in record['received']:
            key=tuple(key)
            require(len(key)==3 and all(map(natural,key)) and key in expected,'EP_MC2_ORIGIN')
            row=expected.pop(key)
            require(row[2]//local==i,'EP_MC2_DESTINATION')
            dest.append(row)
        result[r]=dest
    require(not expected,'EP_MC2_MISSING')
    return result


def _read(record,binding,layout,coverage,branch,unit,layer,li,rank,ballot,local,delta_link):
    """Validate pinned call arguments, independent of which slots got real work."""
    flags={}
    reads=record['reads']
    require(len(reads)==2,'EP_TWO_READERS')
    for role,reader,fields in zip(('w13','w2'),reads,layout,strict=True):
        op=reader['branch']
        if branch=='MegaMoE':
            allowed=('w8_mega',)
        elif branch=='FusedMC2':
            allowed=('w8_fused',)
        elif record['encoding']=='W4A8_DYNAMIC':
            allowed=('w4_gmm','w4_swiglu') if role=='w13' else ('w4_gmm',)
        else:
            allowed=('w8_gmm',)
        require(op in allowed,'EP_OPERATION_READER')
        measurement,flags[role]=operand_slots(fields,coverage,op,role,unit,local)
        expected=dict(layer=layer,rank=rank,role=role,branch=op,unit=unit,
                      source=binding[-1][li][1],owner_proposal=binding[3],
                      decision=ballot,delta_link=delta_link,eligible_rows=None,
                      actual_consumption=None,**measurement)
        require(fingerprint(reader)==fingerprint(expected),'EP_ARGUMENT_LINK')
    return flags


def step(group,applied,reports,*,layer,step):
    """Cross-check one collective step. This never enables or qualifies a deployment."""
    from .service_expert_domain import proposal_spec
    from .service_projection_plan import UNITS
    ballot=group.reconcile(applied,phase='applied')['ballot']
    require(group.routing is not None and natural(layer) and natural(step) and step>0,'EP_STEP')
    tp,ep,count,k,layouts=group.routing
    desc={i:(sp,width) for i,sp,width in layouts}
    require(layer in desc and len(reports)==len(ep) and count%len(ep)==0,'EP_ROUTE_SCOPE')
    sp,width=desc[layer]
    local=count//len(ep)
    li=[row[0] for row in group.bindings[0][-1]].index(layer)
    branch=reports[0]['branch']
    require(branch in ('AllGather','AllToAllV','MC2','FusedMC2','MegaMoE'),'EP_UNKNOWN_BRANCH')
    encoding=group.encoding
    digest=group.digest
    fused=branch in ('FusedMC2','MegaMoE')
    require(not fused or encoding=='W8A8_DYNAMIC','EP_OPAQUE_W4_BRANCH')
    unit=UNITS[proposal_spec(group.name,encoding)[0].mode]
    by_rank={}
    views={}
    for binding,projection,layout,r in zip(group.bindings,applied,group.writers,reports,strict=True):
        rank,boot=binding[:2]
        require(natural(r['rank']) and r['rank']==rank and r['boot']==boot and
                r['decision']==ballot and r['group']==digest and r['branch']==branch and
                r['encoding']==encoding and natural(r['layer']) and r['layer']==layer and
                natural(r['step']) and r['step']==step and r['sp'] is sp and
                natural(r['sp_size']) and r['sp_size']==width and
                tuple(r['ep'])==ep and all(map(natural,r['ep'])),'EP_STEP_IDENTITY')
        if fused:
            # Fused kernels expose operand lists, not internal GMM edges.
            # Do not manufacture hidden-state observations for those stages.
            require(_digest(r['fused_output']) and r['fused_output']==r['finalize_input']
                    and _digest(r['final']) and r['final']==r['local_reader'],'EP_FUSED_RETURN')
        else:
            require(_digest(r['dispatch_output']) and r['dispatch_output']==r['w13_input']
                and _digest(r['activation']) and r['activation']==r['w2_input']
                and _digest(r['w2_output']) and r['w2_output']==r['combine_input']
                and _digest(r['final']) and r['final']==r['local_reader'],'EP_STEP_EDGES')
        coverage=slot_coverage(layout[li],projection['layers'][li],local)
        views[rank]=_read(r,binding,layout[li],coverage,branch,unit,layer,li,rank,ballot,local,
                          fingerprint(projection['layers'][li]['slot_deltas']))
        by_rank[rank]=r
    source=_source(tp,by_rank)
    prepared={r:_prepared(by_rank[r],source,k,count) for r in ep}
    active=Counter(x for r in ep for x in prepared[r][0] if x is not None)
    copies=len(ep) if branch=='AllGather' else 1
    require(active==Counter({x:copies for x in source}),'EP_SOURCE_MULTIPLICITY')
    for dp,team in enumerate(tp):
        # The return can be replicated or split, but every effective token
        # must reach its source engine exactly once per intended reader.
        returns=Counter()
        for rank in team:
            record=by_rank[rank]
            seen=set()
            for item in record['returned']:
                if item is None:
                    continue
                ix,token=item
                require(natural(ix) and (dp,ix) in source and ix not in seen
                        and token==fingerprint(record['source'][ix][:3]),'EP_RETURN_ORIGIN')
                seen.add(ix)
                returns[ix]+=1
        require(returns==Counter({ix:(1 if sp else len(team))
                                   for engine,ix in source if engine==dp}),'EP_RETURN_COUNT')
    if branch=='AllGather':
        orders=_gather(ep,by_rank,prepared,local)
    else:
        for dp,team in enumerate(tp):
            require(all(x is None or x[0]==dp for r in team for x in prepared[r][0]),
                    'EP_WRONG_ENGINE')
        if fused:
            # Dispatch is internal. The output alone cannot bind an active
            # physical slot even if a returned histogram agrees.
            expected=Counter(x[2] for r in ep for x in _route_rows(prepared[r],by_rank[r]['mask']))
            for i,r in enumerate(ep):
                require(_counts(by_rank[r]['counts'],local)==tuple(expected[i*local+j]
                        for j in range(local)),'EP_FUSED_COUNTS')
            orders=None
        else:
            orders=(_all_to_all if branch=='AllToAllV' else _mc2)(ep,by_rank,prepared,local)
    outcome=dict(step=step,layer=layer,branch=branch,group=group.digest,ballot=ballot,
                 bound_arguments=len(ep)*2,tokens=len(source),expected_pairs=k*len(source),
                 readback=fingerprint(reports),actual_consumption=None,qualification_granted=False,
                 recovery_proven=False,write_authorized=False)
    if orders is None:
        return dict(outcome,business_pairs=None,reason='EP_DISPATCH_MAP_UNOBSERVED')
    rows=[]
    busy={dp for dp,_ in source}
    for i,rank in enumerate(ep):
        rec=by_rank[rank]
        sizes=_counts(rec['counts'],local)
        order=orders[rank]
        require(sum(sizes)==len(order) and tuple(x[2] for x in order)==tuple(
                i*local+s for s,n in enumerate(sizes) for _ in range(n)),'EP_READER_ORDER')
        engine=0 if rank in tp[0] else 1
        valid=[x for x in order if x[0] is not None]
        changes={}
        for role,flags in views[rank].items():
            eligible=[flags[expert%local] for _,_,expert in valid]
            changes[role]=dict(changed=eligible.count(True),unchanged=eligible.count(False),
                               unresolved=eligible.count(None))
        rows.append(dict(rank=rank,actual_pairs=len(valid),excluded=len(order)-len(valid),
                         remote=sum(origin[0]!=engine for origin,_,_ in valid),
                         remote_idle=len(valid) if engine not in busy else 0,operands=changes,
                         ordered_pairs=fingerprint(order)))
    pairs=sum(d['actual_pairs'] for d in rows)
    require(pairs==outcome['expected_pairs'],'EP_LOST_ROUTES')
    return dict(outcome,owners=rows,business_pairs=pairs,reason=None if pairs else 'NO_EFFECTIVE_ROWS')
