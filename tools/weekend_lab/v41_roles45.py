"""Read-only full V4.1 role evidence, independent of the four-layer trial grant."""
import hashlib
import json
from pathlib import Path

FIELDS=('num_hidden_layers','num_attention_heads','index_n_heads','index_head_dim',
        'index_source_layer_ids','kv_source_layer_ids','compress_ratios','index_topk',
        'candidate_source_layer_id','candidate_topk_blocks','candidate_block_size',
        'engram_layer_ids','sliding_window')
REFERENCE={
    'config.json':'43d3b2bc55626893d59275b32e04068c0fc916f5c382eb91de73bdbade9c88f7',
    'quant_model_description.json':'1bc65590c213a620738477020127e99a8df5394cfec284198005df33d526178c',
}


def require(ok, code):
    if not ok:
        raise ValueError(code)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def metadata(root):
    blobs={name:(root/name).read_bytes() for name in REFERENCE}
    hashes={name:hashlib.sha256(content).hexdigest() for name,content in blobs.items()}
    cfg=json.loads(blobs['config.json'])
    return hashes,cfg.get('text_config') or cfg,json.loads(blobs['quant_model_description.json'])


def describe(hashes,cfg,quant,effective):
    raw={f:cfg[f] for f in FIELDS}
    n=raw['num_hidden_layers']
    require(n==40,'FULL_MODEL_DEPTH')
    require(raw==effective, 'PARSER_DIVERGENCE')
    routes={}
    for role,part in [('query','indexer.wq_b'),('key','indexer.wk'),('compressed','compressor.wkv')]:
        routes[role]=[i for i in range(n) if 'layers.%d.attn.%s.weight'%(i,part) in quant]
    index,kv=raw['index_source_layer_ids'],raw['kv_source_layer_ids']
    require(routes['query']==index and routes['key']==routes['compressed']==kv,'QUANT_OWNERS')
    require(set(kv)<=set(index) and kv and index and all(0<=i<n for i in index),'SOURCE_IDS')
    candidates=raw['candidate_source_layer_id']
    require(candidates in kv and candidates in index and len(raw['compress_ratios'])>=n,'CANDIDATE')
    roles=[]
    for layer in range(n):
        k=max((i for i in kv if i<=layer),default=None)
        q=max((i for i in index if i<=layer),default=None)
        ratio=raw['compress_ratios'][layer]
        require((k is None)==(q is None)==(ratio==0),'COMPRESSED_LAYER')
        roles.append(dict(layer=layer,ratio=ratio,kv=k,index=q,
                          candidate=candidates if q is not None and q>candidates else None))
    return dict(metadata=hashes,reference_match=hashes==REFERENCE,fields=raw,owners=routes,
                projected_roles=roles,role_sha256=digest([raw,routes,roles]),
                device_used=False,loaded_model=False,actual_routing_proven=False,
                bound=False,qualification_granted=False)


def installed(root):
    from vllm.transformers_utils.config import get_config, get_hf_text_config
    from fault_injection.b3.service_profiles import V41
    hashes,raw,quant=metadata(root)
    config=get_config(str(root),trust_remote_code=False)
    text=get_hf_text_config(config)
    effective={f:getattr(text,f) for f in FIELDS}
    evidence=describe(hashes,raw,quant,effective)
    source=V41.index_source(text)
    require(source==effective['index_source_layer_ids'][0],'FIRST_SOURCE')
    evidence.update(parser=type(config).__name__,text_parser=type(text).__name__,first_index_source=source)
    return evidence


if __name__=='__main__':
    print('FULL45 '+json.dumps(installed(Path('/model')),sort_keys=True))
