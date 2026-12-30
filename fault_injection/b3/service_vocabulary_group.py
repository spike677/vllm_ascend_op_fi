"""Whole-group ownership rules for a single vocabulary quantization block."""
from .vocabulary_contract import review
from .foundation_binding import require


def block_owner(partitions, members, tokens, *, sparse=False):
    """Only a complete local group may be encoded in one operation.

    Validate all ranks, including padding and reordered global rank ids.
    Local row coordinates are expectations. A zero-write claim still needs
    evidence from the active provider and from the corresponding clean.
    """
    require(len(tokens)>=2 and all(type(t) is int and t>=0 for t in tokens)
            and all((a<b if sparse else a+1==b) for a,b in zip(tokens,tokens[1:])), 'VOCAB_GROUP_IDS')
    for row in partitions:
        require(all(type(row[k]) is int for k in ('rank','local_rank','tp_size'))
                and all(type(m) is int for m in row['members']), 'VOCAB_PARTITION_INTEGER')
    proof=review(partitions,members,tokens,sparse=sparse)
    owners={proof['token_owners'][t][0] for t in tokens}
    require(len(owners)==1, 'VOCAB_BLOCK_SPANS_SHARDS')
    owner,=owners
    return dict(owner=owner, members=list(members), tokens=list(tokens),
                local={key:r['local_rows'] for key,r in proof['by_rank'].items()})

def validate_group(sites, members, spec):
    """Join the per-boot witnesses before granting any member a write."""
    require(len(sites)==len(members) and all(s['role']==spec.role.key for s in sites),
            'VOCAB_ROLE_GROUP')
    snapshots=[s['ownership']['partition'] for s in sites]
    tokens=sites[0]['dispatch']['tokens']
    require(2<=len(tokens)<=512 and len(tokens)*sites[0]['operands']['weight']['shape'][1]*2
            <=spec.snapshot_cap_bytes,'VOCAB_BUDGET')
    plan=block_owner(snapshots,members,tokens,sparse=True)
    for rank,site,row in zip(members,sites,snapshots):
        local=plan['local'][str(rank)]
        w=site['operands']['weight']
        require(row['rank']==rank and site['ownership']['local_rows']==local
                and site['dispatch']['group']==list(members)
                and site['dispatch']['tokens']==list(tokens)
                and site['dispatch']['owner']==plan['owner']
                and w['local_rows']==local and w['dtype']=='torch.bfloat16'
                and len(w['shape'])==2 and w['shape'][0]==row['weight_rows']
                and w['shape'][1]==sites[0]['operands']['weight']['shape'][1],
                'VOCAB_GROUP_WITNESS')
        require((local and type(w['sha256']) is str and len(w['sha256'])==64
                 and all(c in '0123456789abcdef' for c in w['sha256']))
                or (not local and w['sha256'] is None),'VOCAB_BLOCK_SEAL')
    return plan
