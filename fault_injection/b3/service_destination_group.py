"""Ordered TP head ownership for same-token attention delivery to HC."""


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def partition(members,rank,heads,dim,width):
    size=len(members)
    require(size>0 and all(type(r) is int and r>=0 for r in members)
            and len(set(members))==size and type(rank) is int and rank in members
            and all(type(x) is int and x>0 for x in (heads,dim,width))
            and heads%size==0 and dim<=width,'DESTINATION_GROUP')
    n=heads//size
    start=members.index(rank)*n
    taken=min(n,width//dim)
    return dict(rank=rank,local_heads=[start,start+n],source_heads=[start,start+taken],
                columns=taken*dim,local_width=n*dim,complete=taken==n)


def validate_group(sites,members,spec):
    require(len(sites)==len(members)>0 and spec.mode=='attention_residual' and
            type(spec.gain) is int and spec.gain==1,'DESTINATION_MEMBERS')
    d=sites[0]['dispatch']
    model=d['model']
    require(model in ('q4','v41') and d['group']==list(members)
            and d['consumer']==spec.role.reader(model)
            and d['stage']==('before_gate' if model=='q4' else 'before_inverse_rope')
            and d['channel']==spec.gain-1 and d['channels']>d['channel']
            and d['unsharded_tokens'] is True and d['sources'],
            'DESTINATION_GROUP_PATH')
    for rank,site in zip(members,sites,strict=True):
        where=partition(members,rank,d['heads'],d['head_dim'],d['width'])
        require(site['site']==sites[0]['site'] and site['site'].endswith('.self_attn')
                and site['method']==('Q4Destination' if model=='q4' else 'V41Destination')
                and site['role']==spec.role.key and site['dispatch']==d
                and site['ownership']==where and site['operands']['head_dim']==d['head_dim']
                and site['operands']['heads']*len(members)==d['heads'],
                'DESTINATION_MEMBER')
