"""Actual N-rank vocabulary ownership, including both padded partitions.

This is metadata validation only. It does not change the vocabulary_zero
handler or silently extend it to added-vocabulary tokens.
"""
from .foundation_binding import require

FIELDS=tuple(prefix+name+'_index' for prefix in ('padded_org_vocab_','padded_added_vocab_',
                                               'org_vocab_','added_vocab_') for name in ('start','end'))


def describe(module, *, rank, members):
    shard=module.shard_indices
    return dict(rank=rank,members=list(members),local_rank=module.tp_rank,tp_size=module.tp_size,
        org_vocab_size=module.org_vocab_size,vocab_size=module.num_embeddings,
        org_vocab_size_padded=module.org_vocab_size_padded,vocab_size_padded=module.num_embeddings_padded,
        weight_rows=module.weight.shape[0],shard={name:getattr(shard,name) for name in FIELDS})


def review(rows,members,token_ids,*,sparse=False):
    require(members and len(set(members))==len(members) and all(type(r) is int and r>=0 for r in members),
            'VOCAB_ACTUAL_MEMBERS_REQUIRED')
    require(len(rows)==len(members) and {r['rank'] for r in rows}==set(members),'VOCAB_ALL_RANKS_REQUIRED')
    require(len(set(token_ids))==len(token_ids) and token_ids and all(type(t) is int and t>=0 for t in token_ids),
            'VOCAB_TARGET_TOKEN_IDS')
    by_rank={r['rank']:r for r in rows};first=rows[0]
    common=('org_vocab_size','vocab_size','org_vocab_size_padded','vocab_size_padded')
    require(all(all(type(r.get(k)) is int and r[k]==first[k] for k in common) for r in rows),'VOCAB_GLOBAL_SIZES_DIVERGED')
    org,total,opad,tpad=(first[k] for k in common)
    require(0<org<=total<=tpad and org<=opad<=tpad and opad%len(members)==0 and (tpad-opad)%len(members)==0,
            'VOCAB_GLOBAL_PADDING_INVALID')
    # The unchanged handler targets original vocabulary rows only. An added
    # token needs its own handler contract, even though the layout is known.
    require(all(t<org for t in token_ids),'VOCAB_ADDED_OR_OUTSIDE_TARGET_UNSUPPORTED')
    mapping={};covered={t:[] for t in token_ids}
    for local,rank in enumerate(members):
        row=by_rank[rank];s=row['shard']
        require(row['members']==list(members) and row['local_rank']==local and row['tp_size']==len(members),
                'VOCAB_GROUP_ROLE_CHANGED')
        require(set(s)==set(FIELDS) and all(type(v) is int for v in s.values()),'VOCAB_SHARD_FIELDS_REQUIRED')
        po=opad//len(members);pa=(tpad-opad)//len(members)
        expected=dict(padded_org_vocab_start_index=local*po,padded_org_vocab_end_index=(local+1)*po,
            padded_added_vocab_start_index=org+local*pa,padded_added_vocab_end_index=org+(local+1)*pa,
            org_vocab_start_index=min(local*po,org),org_vocab_end_index=min((local+1)*po,org),
            added_vocab_start_index=min(org+local*pa,total),added_vocab_end_index=min(org+(local+1)*pa,total))
        require(s==expected,'VOCAB_ACTUAL_SHARD_PARTITION_MISMATCH')
        require(type(row['weight_rows']) is int and row['weight_rows']==po+pa,'VOCAB_PHYSICAL_ROWS_OR_PADDING')
        local_rows=sorted(t-s['org_vocab_start_index'] for t in token_ids
                          if s['org_vocab_start_index']<=t<s['org_vocab_end_index'])
        require(sparse or not local_rows or local_rows[-1]-local_rows[0]+1==len(local_rows),
                'VOCAB_NONCONTIGUOUS_HANDLER_REGION')
        for t in token_ids:
            if s['org_vocab_start_index']<=t<s['org_vocab_end_index']:covered[t].append(rank)
        mapping[str(rank)]=dict(local_rows=local_rows,zero_write_proven=not local_rows,
            org_valid=s['org_vocab_end_index']-s['org_vocab_start_index'],org_padding=po-(s['org_vocab_end_index']-s['org_vocab_start_index']),
            added_local_offset=po,added_valid=s['added_vocab_end_index']-s['added_vocab_start_index'],
            added_padding=pa-(s['added_vocab_end_index']-s['added_vocab_start_index']))
    require(all(len(owners)==1 for owners in covered.values()),'VOCAB_TARGET_OWNERSHIP_NOT_UNIQUE')
    return dict(members=list(members),token_owners=covered,by_rank=mapping,actual_shards_checked=True,
                injection_allowed=False,qualification_granted=False)
