"""N-rank checks on concrete shard facts; no TP2 qualification shortcut."""

def require(ok,code):
    if not ok:raise ValueError(code)


def collect(runtime,definition,pairs):
    """Read actual partition attributes after provider source validation."""
    kind=definition['sharding'];group=runtime.group
    if kind not in ('vocabulary','kv_head','communication','batch_shared'):return None
    common=dict(rank=runtime.rank,members=list(group.members));sites={}
    for site,module in pairs:
        value=dict(common)
        if kind=='vocabulary':
            if definition['scope']=='sampler.exponential_noise':
                # Noise consumes gathered probabilities. Its module does not
                # own a vocabulary shard; read the actual producer LM head.
                require(module is runtime.runner.sampler,'SHARD_SAMPLER_IDENTITY')
                language=getattr(runtime.model,'language_model',runtime.model)
                head=getattr(language,'lm_head',None)
                require(head is not None,'SHARD_SAMPLER_HEAD_REQUIRED')
                proof=runtime.component_registry.bind('decoder.logits',head)
                names=[name for name,obj in runtime.modules.items() if obj is head]
                require(len(names)==1,'SHARD_SAMPLER_HEAD_IDENTITY')
                value.update(operand_layout='gathered_vocabulary_noise',producer_site=names[0],producer_binding=proof)
                module=head
            shard=module.shard_indices;total=getattr(module,'org_vocab_size',None)
            require(type(total) is int and total>0,'SHARD_VOCABULARY_ACTUAL_SIZE_REQUIRED')
            value.update(vocabulary_size=total,start=min(shard.org_vocab_start_index,total),end=min(shard.org_vocab_end_index,total))
        elif kind=='kv_head':
            parent=runtime.modules.get(site.rsplit('.',1)[0]);projection=getattr(parent,'qkv_proj',None)
            require(projection is not None,'SHARD_KV_PROJECTION_REQUIRED')
            total=getattr(projection,'total_num_kv_heads',None);local=getattr(projection,'num_kv_heads',None)
            replicas=getattr(projection,'num_kv_head_replicas',None)
            require(all(type(v) is int and v>0 for v in (total,local,replicas)),'SHARD_KV_ACTUAL_FIELDS')
            require(projection.tp_rank==group.local_rank and projection.tp_size==len(group.members),'SHARD_KV_ACTUAL_GROUP')
            require((len(group.members)>=total and len(group.members)%total==0 and replicas==len(group.members)//total and local==1)
                or (len(group.members)<total and total%len(group.members)==0 and replicas==1 and local==total//len(group.members)),'SHARD_KV_LOADER_GEOMETRY')
            require(getattr(module,'num_kv_heads',None)==local,'SHARD_KV_READER_HEAD_COUNT')
            start=(projection.tp_rank//replicas)*local
            value.update(total_heads=total,local_heads=local,head_ids=list(range(start,start+local)),replication=replicas)
        elif kind=='communication':value.update(collective_members=list(runtime.comm_group.ranks))
        else:
            cfg=runtime.runner.vllm_config.scheduler_config
            value.update(max_num_seqs=cfg.max_num_seqs)
        sites[site]=value
    require(bool(sites),'SHARD_TARGETS_REQUIRED')
    return dict(kind=kind,sites=sites)


def review_control_catalogue(entries,members):
    """Every control worker responds; shard coverage is proved per data group."""
    from .control_topology import review_identities
    require(isinstance(entries,list) and len(entries)==len(members) and all(entries),'SHARD_CATALOGUE_ALL_RANKS')
    identities=[];partitions={}
    for entry in entries:
        sites=entry.get('sites');require(isinstance(sites,dict) and sites,'SHARD_TARGETS_REQUIRED')
        facts=list(sites.values());require(all(isinstance(f,dict) for f in facts),'SHARD_FACT_FIELDS')
        rank=facts[0].get('rank');data=facts[0].get('members')
        require(isinstance(data,(list,tuple)) and rank in data,'SHARD_DATA_GROUP_REQUIRED')
        require(all(f.get('rank')==rank and f.get('members')==data for f in facts),'SHARD_WORKER_GROUP_CHANGED')
        identities.append(dict(ok=True,rank=rank,value=dict(members=list(members),data_members=data,local_rank=data.index(rank))))
        partitions.setdefault(tuple(data),[]).append(entry)
    review_identities(identities)
    require(len({e.get('kind') for e in entries})==1,'SHARD_RECIPE_KIND_CHANGED')
    return [dict(data_members=list(data),sites=review_catalogue(rows,data)) for data,rows in partitions.items()]


def review_catalogue(entries,members):
    """Host collects all TP members before any enable RPC is sent."""
    require(len(entries)==len(members) and all(entries),'SHARD_CATALOGUE_ALL_RANKS')
    kinds={r['kind'] for r in entries};require(len(kinds)==1,'SHARD_RECIPE_KIND_CHANGED')
    sites=set(entries[0]['sites']);require(sites and all(set(r['sites'])==sites for r in entries),'SHARD_TARGET_SET_CHANGED')
    return {site:review(next(iter(kinds)),members,[r['sites'][site] for r in entries]) for site in sorted(sites)}


def review(kind,members,rows):
    members=tuple(members)
    require(members and len(set(members))==len(members),'SHARD_MEMBER_SET')
    require(len(rows)==len(members) and sorted(r.get('rank',-1) for r in rows)==sorted(members),'SHARD_ALL_RANKS_REQUIRED')
    require(all(tuple(r.get('members',()))==members for r in rows),'SHARD_GROUP_CHANGED')
    rows=sorted(rows,key=lambda r:members.index(r['rank']))
    if kind=='vocabulary':
        require(len({r.get('vocabulary_size') for r in rows})==1,'SHARD_VOCABULARY_GLOBAL_SIZE')
        total=rows[0].get('vocabulary_size');require(type(total) is int and total>0,'SHARD_VOCABULARY_SIZE')
        spans=sorted((r['start'],r['end']) for r in rows)
        end=0
        for start,stop in spans:
            require(type(start) is int and type(stop) is int and start==end and start<=stop<=total,'SHARD_VOCABULARY_GAP_OR_OVERLAP')
            end=stop
        require(end==total,'SHARD_VOCABULARY_INCOMPLETE')
    elif kind=='kv_head':
        require(len({r.get('total_heads') for r in rows})==1,'SHARD_KV_GLOBAL_SIZE')
        total=rows[0].get('total_heads');require(type(total) is int and total>0,'SHARD_KV_HEAD_COUNT')
        counts={h:0 for h in range(total)}
        for r in rows:
            ids=r.get('head_ids',[])
            require(ids and len(ids)==len(set(ids)) and len(ids)==r.get('local_heads'),'SHARD_KV_LOCAL_HEADS')
            require(all(type(h) is int and h in counts for h in ids),'SHARD_KV_HEAD_RANGE')
            for h in ids:counts[h]+=1
        require(len(set(counts.values()))==1 and min(counts.values())>0,'SHARD_KV_COVERAGE_OR_REPLICATION')
    elif kind=='communication':
        require(len(members)>1,'COMMUNICATION_REQUIRES_MULTIPLE_RANKS')
        require(all(tuple(r.get('collective_members',()))==members for r in rows),'SHARD_COLLECTIVE_GROUP_CHANGED')
    elif kind=='batch_shared':
        require(all(type(r.get('max_num_seqs')) is int and r['max_num_seqs']>=2 for r in rows),'BATCH_SHARED_REQUIRES_MULTIPLE_SEQUENCES')
        # Live frame rows are checked at the shared producer; capacity is not
        # evidence that two requests were actually co-scheduled.
    else:raise ValueError('SHARD_KIND_UNKNOWN')
    return dict(kind=kind,members=list(members),state='available_unvalidated',
        facts=rows,role_trial_required=True,qualified=False)
