"""Bind the first configured V4.1 index source by its original model layer number."""
from rules17 import require


def index_target(model, cfg):
    ids = tuple(cfg.index_source_layer_ids)
    require(ids and all(type(i) is int and 0 <= i < cfg.num_hidden_layers for i in ids)
            and tuple(sorted(set(ids))) == ids, 'INDEX_SOURCE_IDS')
    idx = ids[0]
    require(idx in cfg.kv_source_layer_ids and cfg.compress_ratios[idx] == 2, 'INDEX_SOURCE_RATIO')
    require((cfg.q_lora_rank,cfg.index_n_heads,cfg.index_head_dim)==(1280,32,128), 'INDEX_GEOMETRY')
    suffix = f'layers.{idx}.self_attn.indexer.wq_b'
    matches = [(n,m) for n,m in model.named_modules() if n==suffix or n.endswith('.'+suffix)]
    require(len(matches)==1, 'INDEXER_COUNT')
    name, module = matches[0]
    require(model.get_submodule(name) is module, 'INDEX_MODULE_ALIAS')
    require(tuple(module.weight.shape)==(cfg.q_lora_rank,cfg.index_n_heads*cfg.index_head_dim), 'INDEXER_SHAPE')
    return name, module
