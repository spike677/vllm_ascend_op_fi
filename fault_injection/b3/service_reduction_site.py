"""Dense unbiased LM-head reduction, with no ownership of parameter writes."""
from .quant_squeeze_v2 import require
from .service_admission import identify, location_identity, runner_api
from .service_profiles import Q4,V41
from .service_catalogue import CONTRACTS, ORDER_NAME, NONFINITE_NAME, FP16_RANGE, NONFINITE, ORDER, RANGE_NAME, RANGE
from .service_vocabulary_site import check_path,SITE,delivery
from .vocabulary_contract import describe,review


def local_partition(head, members, member):
    p=describe(head,rank=members[member],members=members)
    n=p['org_vocab_size']
    width=p['weight_rows']
    shard=p['shard']
    require(p['tp_size']==len(members) and p['local_rank']==member
            and n==p['vocab_size']==p['org_vocab_size_padded']==p['vocab_size_padded']
            and n==width*len(members) and n>0,'ORDER_UNPADDED_HEAD')
    for prefix in ('org_vocab','padded_org_vocab','added_vocab','padded_added_vocab'):
        start,end=((member*width,(member+1)*width)
                   if prefix in ('org_vocab','padded_org_vocab') else (n,n))
        require((shard[prefix+'_start_index'],shard[prefix+'_end_index'])==(start,end),
                'ORDER_LOCAL_COLUMNS')
    return p


def validate_group(sites,members,spec):
    """Every original column is read once. No designated writer rank."""
    require(len(sites)==len(members)>0,'ORDER_GROUP_SIZE')
    output=spec.role==NONFINITE
    require(output or spec.role in (ORDER,RANGE),'HEAD_ROLE')
    parts=[s['ownership']['partition'] for s in sites]
    # One contiguous sentinel per shard, in addition to exact shard boundaries.
    sentinels=tuple(p['shard']['org_vocab_start_index'] for p in parts)
    review(parts,members,sentinels)
    for rank,s,p in zip(members,sites,parts):
        d,w=s['dispatch'],s['operands']['weight']
        require(p['rank']==rank and p['org_vocab_size']==p['vocab_size_padded']==p['vocab_size']
                and p['weight_rows']*len(members)==p['org_vocab_size']
                and d==sites[0]['dispatch'] and d['group']==list(members)
                and s['role']==spec.role.key
                and w['shape']==[p['weight_rows'],d['hidden']]
                and w['dtype']=='torch.bfloat16' and w['stride']==[d['hidden'],1]
                and d['storage_format']==2 and d['mode']=='STANDARD'
                and d['consumer']==spec.role.reader('q4' if output or spec.role==RANGE else None)
                and d['hidden']>0 and d['gather']==delivery(len(members)),'ORDER_SITE_GROUP')
        if spec.role==RANGE:
            from .service_matmul_call import reference
            plan=reference(d['hidden'],spec.gain)
            require(s['site']==SITE and s['method']=='Q4Range'
                    and d['pattern']==plan.pattern and d['exponent']==plan.exponent
                    and d['operator']=='aten.linear.default'
                    and d['weight_backing']>=p['weight_rows']*d['hidden']*2,
                    'RANGE_HEAD_SITE')
        elif output:
            require(d['feature']==('row_abs_argmax' if spec.mode=='fp16_overflow' else 0) and d['columns']==spec.gain==1 and
                    s['site']==SITE and s['method']=='Q4Nonfinite','NONFINITE_HEAD_SITE')
        else:
            require(d['groups']==spec.gain and d['hidden']%spec.gain==0
                    and d['hidden']//spec.gain>=16,'ORDER_SITE_GROUP')


def candidate(runner,identity,*,name=ORDER_NAME):
    from vllm.distributed.parallel_state import get_tp_group
    from torch_npu import get_npu_format
    import torch
    from .service_reduction import Q4Reduction,V41Reduction

    require(name in (ORDER_NAME,NONFINITE_NAME,FP16_RANGE,RANGE_NAME),'HEAD_CONTRACT')
    spec=CONTRACTS[name]
    model=identify(runner)
    q4=model is Q4
    require((q4 and runner_api(runner)=='v2' and runner.batch_sharder is None)
            or (model is V41 and runner_api(runner) in ('v1','v2')),'ORDER_RUNNER')
    if name==RANGE_NAME:
        from .service_matmul_head import Q4Range
        require(q4,'RANGE_HEAD_MODEL')
        adapter=Q4Range
    elif spec.role==NONFINITE:
        from .service_nonfinite_head import Q4Nonfinite
        require(q4,'NONFINITE_HEAD_MODEL')
        adapter=Q4Nonfinite
    else:
        adapter=Q4Reduction if q4 else V41Reduction
    head=runner.model.get_submodule(SITE)
    processor=runner.model.get_submodule('language_model.logits_processor')
    group=get_tp_group()
    members=identity['tp']
    require(list(group.ranks)==members and group.world_size==len(members)
            and members[group.rank_in_group]==identity['rank'],'ORDER_TP')
    evidence=check_path(head,processor,q4)
    p=local_partition(head,members,group.rank_in_group)
    width=runner.vllm_config.model_config.hf_text_config.hidden_size
    w=head.weight
    require(w.dtype==torch.bfloat16 and w.is_contiguous() and w.shape==(p['weight_rows'],width)
            and width>0 and get_npu_format(w)==2 and (spec.role==NONFINITE or
            (width%spec.gain==0 and width//spec.gain>=16)),
            'ORDER_OPERAND_LAYOUT')
    # Read-only access does not require an untied embedding or independent backing.
    proof=adapter.operands(head)
    scope=dict(partition=p)
    facts=dict(group=list(members),hidden=width,storage_format=2,
               mode='STANDARD',gather=delivery(len(members)),consumer=spec.role.reader(adapter.model))
    if name==RANGE_NAME:
        from .service_matmul_call import reference
        from .service_matmul_layout import backing
        plan=reference(width,spec.gain)
        facts.update(pattern=plan.pattern,exponent=plan.exponent,operator='aten.linear.default',
                     weight_backing=backing(w))
    else:
        facts.update(dict(feature='row_abs_argmax' if name==FP16_RANGE else 0,
                          columns=spec.gain) if spec.role==NONFINITE else dict(groups=spec.gain))
    authority=proof
    if 'roles' in identity:
        from .bindings.single import head_authority
        authority=head_authority(head,adapter,proof)
    witness=location_identity(identity,SITE,adapter.__name__,scope,
                              dict(operands=authority,role=spec.role.version,dispatch=facts))
    return dict(site=SITE,method=adapter.__name__,role=spec.role.key,dispatch=facts,upstream=evidence,
                ownership=scope,witness=witness,operands=proof,replica=None),head,adapter
