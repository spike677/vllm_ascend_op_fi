"""Head ownership derived from observed loader semantics and actual TP members."""
from .environment import fingerprint
from .foundation_binding import require
from .kv_slot_contract import head_ownership

CONSTRUCTOR=('vllm_ascend.ops.linear','AscendQKVParallelLinear.__init__',
    '24580cd816b38d968855b8ed35bbaa04f5a9c0bfb168c0af950739855bee6b95')
LOADER=('vllm.model_executor.layers.linear','QKVParallelLinear.weight_loader',
    '10b1ebae493158ca1074aef37a9f466f4e8e536c5a71d91c5b66062095ce3a44')


def local_heads(rank,members,head,cache_shape):
    require(type(members) is tuple and members and len(set(members))==len(members)
        and rank in members,'KV_HEAD_LOADER_MEMBERS')
    f=head['fields'];identity=head['loader_identity'];parameters=identity.get('parameters',{})
    require(identity.get('complete') is True and identity.get('custom_op_absent') is True,
        'KV_HEAD_LOADER_INCOMPLETE')
    require(identity.get('type')=='vllm_ascend.ops.linear.AscendQKVParallelLinear', 'KV_HEAD_PROJECTION_UNREVIEWED')
    functions=identity.get('functions',[])
    expected_names={'qkv_constructor'}|{'parameter:'+name for name in parameters}
    require(len(functions)==len(expected_names) and {row.get('name') for row in functions}==expected_names,
        'KV_HEAD_CONSTRUCTOR_AND_LOADERS_REQUIRED')
    for row in functions:
        expected=CONSTRUCTOR if row['name']=='qkv_constructor' else LOADER
        require((row.get('module'),row.get('qualname'),row.get('source_sha256'))==expected,
            'KV_HEAD_LOADER_SOURCE_UNREVIEWED')
    require('weight' in parameters and all(p.get('bound_to_projection') is True and p.get('loader')=='weight_loader'
        for p in parameters.values()),'KV_HEAD_PARAMETER_LOADER_UNPROVEN')
    weight=parameters['weight'];fields=weight['fields']
    require(weight['dtype']=='torch.int8' and len(weight['shape'])==2
        and type(fields.get('output_dim')) is int and fields['output_dim'] in (0,1)
        and fields.get('packed_dim') is None and fields.get('pack_factor') is None
        and fields.get('is_sharded_weight') in (None,False)
        and fields.get('use_bitsandbytes_4bit') in (None,False),'KV_HEAD_WEIGHT_LOADING_SCHEME_UNREVIEWED')
    require(all(type(f.get(k)) is int and f[k]>0 for k in
        ('total_num_kv_heads','num_kv_heads','num_kv_head_replicas','head_size','v_head_size','tp_size'))
        and type(f.get('tp_rank')) is int and f['tp_rank']==members.index(rank)
        and f['tp_size']==len(members),'KV_HEAD_LOADER_ACTUAL_GROUP')
    total,local,replicas,world=f['total_num_kv_heads'],f['num_kv_heads'],f['num_kv_head_replicas'],len(members)
    require((world>=total and world%total==0 and replicas==world//total and local==1)
        or (world<total and total%world==0 and replicas==1 and local==total//world),
        'KV_HEAD_CONSTRUCTOR_GEOMETRY')
    require(f['v_head_size']==f['head_size'] and list(cache_shape[2:])==[local,f['head_size']],
        'KV_HEAD_LOADER_CACHE_GEOMETRY')
    # The pinned actual loader uses tp_rank // num_kv_head_replicas for K/V,
    # then narrows by local_heads * head_size. No rank%2 or supplied head IDs.
    start=(f['tp_rank']//replicas)*local
    row=dict(rank=rank,head_ids=list(range(start,start+local)),cache_shape=list(cache_shape),
        replication=replicas,source_observed=True,loader_identity_sha256=fingerprint(identity))
    return row


def all_rank_heads(members,rows):
    require(len(rows)==len(members) and {r['rank'] for r in rows}==set(members),'KV_HEAD_LOADER_ALL_RANKS')
    require(len({(r['head']['fields']['total_num_kv_heads'],r['head']['fields']['head_size']) for r in rows})==1,
        'KV_HEAD_GLOBAL_GEOMETRY_DIVERGED')
    first=rows[0]['head']['fields']
    observed=[local_heads(r['rank'],members,r['head'],r['cache_shape']) for r in rows]
    proof=head_ownership(members,first['total_num_kv_heads'],first['head_size'],observed)
    proof.pop('sha256');proof.update(observations=observed,binding_granted=False)
    return dict(proof,sha256=fingerprint(proof))
