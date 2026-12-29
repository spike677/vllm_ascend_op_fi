"""Rank membership and ownership. Only runtime values, no model name routing."""
def require(ok, code):
    if not ok: raise ValueError(code)


def collect(runner):
    import torch
    import vllm.distributed.parallel_state as parallel
    cfg=runner.vllm_config
    pc,mc=cfg.parallel_config,cfg.model_config
    rank=torch.distributed.get_rank()
    world=torch.distributed.get_world_size()
    groups={}
    for axis in ('tp','ep','dp','pp'):
        if axis=='ep' and not pc.enable_expert_parallel:
            groups[axis]=[rank]
            continue
        g=getattr(parallel,'get_'+axis+'_group')()
        members=list(g.ranks)
        require(len(members)==torch.distributed.get_world_size(g.cpu_group) and
                members[torch.distributed.get_rank(g.cpu_group)]==rank,'GROUP_DRIFT:'+axis)
        groups[axis]=members
    model=runner.model
    vocab={}
    weights={}
    experts={}
    kv={}
    for key,m in model.named_modules():
        indices=getattr(m,'shard_indices',None)
        if hasattr(indices,'org_vocab_start_index') and hasattr(indices,'org_vocab_end_index'):
            vocab[key]=[int(indices.org_vocab_start_index),int(indices.org_vocab_end_index)]
        start=getattr(m,'physical_expert_start',None)
        end=getattr(m,'physical_expert_end',None)
        if type(start)==int and type(end)==int:experts[key]=[start,end]
        elif type(getattr(m,'global_num_experts',None))==int:
            experts[key]=dict(total=m.global_num_experts,local=getattr(m,'local_num_experts',None),range=None)
        if hasattr(m,'kv_cache'):
            kv[key]=dict(heads=getattr(m,'num_kv_heads',None),head_size=getattr(m,'head_size',None),
                         block=cfg.cache_config.block_size)
        for attr,p in m.named_parameters(recurse=False):
            weights[key+'.'+attr]={k:getattr(p,k,None) for k in ('input_dim','output_dim','packed_dim')
                                     if type(getattr(p,k,None))==int}
    return dict(rank=rank,world=world,**groups,vocab_shards=vocab,weight_axes=weights,
                kv_heads=mc.get_num_kv_heads(pc),kv=kv,expert_shards=experts,
                kv_total=mc.get_total_num_kv_heads(),load_format=str(cfg.load_config.load_format))


def review(facts):
    require(bool(facts),'RANK_SET')
    by_rank={x['rank']:x['geometry'] for x in facts}
    world=next(iter(by_rank.values()))['world']
    require(len(by_rank)==len(facts)==world and set(by_rank)==set(range(world)),'RANK_SET')
    for rank,g in by_rank.items():
        require(g['rank']==rank and g['world']==world,'RANK_IDENTITY')
        for axis in ('tp','ep','dp','pp'):
            group=g[axis]
            require(rank in group and len(group)==len(set(group)) and
                    all(k in by_rank and by_rank[k][axis]==group for k in group),'GROUP_DRIFT:'+axis)
        for key,(start,end) in g['vocab_shards'].items():
            require(0<=start<=end,'VOCAB_INVALID')
            ranges=[by_rank[k]['vocab_shards'].get(key) for k in g['tp']]
            require(all(ranges) and ranges[0][0]==0 and all(a[1]==b[0] for a,b in zip(ranges,ranges[1:])),
                    'VOCAB_GAP_OR_OVERLAP')
    return by_rank


def obligation(name):
    return 'OWNERS' if name=='b3.row12.vocabulary_collapse' else 'ALL'


def ownership(name,facts,site=None,tokens=(10,11,12)):
    by_rank=review(facts)
    if obligation(name)=='ALL':return {k:True for k in by_rank}
    result={}
    for rank,g in by_rank.items():
        bounds=g['vocab_shards'].get(site)
        result[rank]=bool(bounds and any(bounds[0]<=t<bounds[1] for t in tokens))
    for token in tokens:
        require(any(g['vocab_shards'][site][0]<=token<g['vocab_shards'][site][1] for g in by_rank.values()
                    if site in g['vocab_shards']),'TOKEN_WITHOUT_OWNER')
    return result
