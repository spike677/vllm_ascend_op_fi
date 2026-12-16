"""Dense unbiased LM-head reduction, with no ownership of parameter writes."""
from .quant_squeeze_v2 import require
from .service_admission import identify, location_identity, runner_api
from .service_profiles import Q4,V41
from .service_vocabulary_site import check_path,SITE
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
    parts=[s['ownership']['partition'] for s in sites]
    # One contiguous sentinel per shard, in addition to exact shard boundaries.
    sentinels=tuple(p['shard']['org_vocab_start_index'] for p in parts)
    review(parts,members,sentinels)
    for rank,s,p in zip(members,sites,parts):
        d,w=s['dispatch'],s['operands']['weight']
        require(p['rank']==rank and p['org_vocab_size']==p['vocab_size_padded']==p['vocab_size']
                and p['weight_rows']*len(members)==p['org_vocab_size']
                and d==sites[0]['dispatch'] and d['group']==list(members)
                and d['groups']==spec.gain and s['role']==spec.role.key
                and w['shape']==[p['weight_rows'],d['hidden']]
                and w['dtype']=='torch.bfloat16' and w['stride']==[d['hidden'],1]
                and d['storage_format']==2 and d['mode']=='STANDARD'
                and d['consumer']==spec.role.reader(None)
                and d['hidden']%spec.gain==0
                and d['hidden']//spec.gain>=16 and d['gather']=='all_gather','ORDER_SITE_GROUP')


def candidate(runner,identity):
    from vllm.distributed.parallel_state import get_tp_group
    from torch_npu import get_npu_format
    import torch
    from .service_catalogue import ORDER_NAME,CONTRACTS
    from .service_reduction import Q4Reduction,V41Reduction

    spec=CONTRACTS[ORDER_NAME]
    model=identify(runner)
    q4=model is Q4
    require((q4 and runner_api(runner)=='v2' and runner.batch_sharder is None)
            or (model is V41 and runner_api(runner)=='v1'),'ORDER_RUNNER')
    adapter=Q4Reduction if q4 else V41Reduction
    head=runner.model.get_submodule(SITE)
    processor=runner.model.get_submodule('language_model.logits_processor')
    group=get_tp_group()
    members=identity['tp']
    require(list(group.ranks)==members and group.world_size==len(members)
            and members[group.rank_in_group]==identity['rank'],'ORDER_TP')
    sources=check_path(head,processor,q4)
    p=local_partition(head,members,group.rank_in_group)
    width=runner.vllm_config.model_config.hf_text_config.hidden_size
    w=head.weight
    require(w.dtype==torch.bfloat16 and w.is_contiguous() and w.shape==(p['weight_rows'],width)
            and width%spec.gain==0 and width//spec.gain>=16 and get_npu_format(w)==2,
            'ORDER_OPERAND_LAYOUT')
    # Read-only access does not require an untied embedding or independent backing.
    proof=adapter.operands(head)
    scope=dict(partition=p)
    facts=dict(sources=sources,group=list(members),groups=spec.gain,hidden=width,storage_format=2,
               mode='STANDARD',gather='all_gather',consumer=spec.role.reader(adapter.model))
    witness=location_identity(identity,SITE,adapter.__name__,scope,
                              dict(operands=proof,role=spec.role.version,dispatch=facts))
    return dict(site=SITE,method=adapter.__name__,role=spec.role.key,dispatch=facts,
                ownership=scope,witness=witness,operands=proof,replica=None),head,adapter
