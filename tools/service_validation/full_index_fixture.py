"""Optional CPU control fixture for the full V4.1 index-source configuration.

The config and quantization metadata come from the checked reference. Roles
are corroborated against the target parser. No actual model is instantiated.
"""
from functools import lru_cache
import json
from pathlib import Path
from v41_roles45 import describe, metadata


@lru_cache(maxsize=1)
def full_index():
    root=Path(__file__).resolve().parent
    reference=json.loads((root/'full-preflight.json').read_bytes())
    proof=reference['parsed']['full']
    hashes,text,quant=metadata(root)
    actual=describe(hashes,text,quant,proof['fields'])
    if (not actual['reference_match'] or proof['metadata']!=hashes
            or actual['role_sha256']!=proof['role_sha256']
            or actual['projected_roles']!=proof['projected_roles']):
        raise ValueError('FULL_METADATA_MISMATCH')
    outer=json.loads((root/'config.json').read_bytes())
    candidates=actual['owners']['query']
    first=proof['first_index_source']
    if not candidates or first!=min(candidates):
        raise ValueError('FULL_FIRST_SOURCE')
    for i in candidates:
        if quant[f'layers.{i}.attn.indexer.wq_b.weight']!='W8A8_DYNAMIC':
            raise ValueError('FULL_QUANTIZATION')
    return outer,text,dict(reference_wheel=reference['wheel'],role_sha256=actual['role_sha256'],
        metadata=hashes,first=first,candidates=candidates,layers=text['num_hidden_layers'],
        projection_shape=[text['q_lora_rank'],text['index_n_heads']*text['index_head_dim']],
        actual_routing_proven=False,loaded_model=False)
