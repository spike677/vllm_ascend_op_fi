"""Reviewed roles from field18 discovery. Geometry is checked against live objects."""
from dataclasses import dataclass


def replica_shape(profile, width):
    """DP2 discovery and CPU evidence only. The TP1 layout is a Qwen4 development case."""
    return (type(width) is int and
            (profile, width) in (('q4', 1), ('q4', 2), ('v41', 8)))


@dataclass(frozen=True)
class ProjectionProfile:
    role: str
    layer_rule: str
    path: str
    layout: str
    source: str
    method: str = 'AscendW8A8DynamicLinearMethod'
    storage_format: int = 29
    hidden: int = 0
    tp2_width: int = 0
    layer: int = -1
    ratio: int = 0
    heads: int = 0
    head_dim: int = 0
    parent: str = ''

    def index_source(self, config):
        sources = tuple(config.index_source_layer_ids)
        if not (sources and all(type(i) is int and 0 <= i < config.num_hidden_layers for i in sources)
                and tuple(sorted(set(sources))) == sources):
            raise ValueError('D032_INDEX_SOURCES')
        # Do not silently switch to a later layer when the reviewed source is missing.
        layer = sources[0]
        if not (layer in config.kv_source_layer_ids and len(config.compress_ratios) > layer
                and config.compress_ratios[layer] == self.ratio):
            raise ValueError('D032_INDEX_RATIO')
        return layer


Q4 = ProjectionProfile('qkv', 'reviewed-layer', 'language_model.model.layers.{layer}.self_attn.qkv_proj',
                       'Q,K,V column partitions', 'field18/q4', hidden=2048, tp2_width=4608, layer=3)
V41 = ProjectionProfile('index_query', 'first-index-source', 'layers.{layer}.self_attn.indexer.wq_b',
                        'replicated index projection', 'field18/v41', hidden=1280, ratio=2,
                        heads=32, head_dim=128, parent='DeepseekV41Indexer')

QWEN4_VLLM_VERSION = '0.1.dev1+g65ada0c40.empty'
V41_VLLM_VERSION = '0.32.0'


@dataclass(frozen=True)
class Deployment:
    model: ProjectionProfile
    tp: int | None = None
    ep: bool | None = None


# The old names express operator expectations, never permission to inject.
PROFILES = {
    'q4': Deployment(Q4),
    'v41': Deployment(V41),
    'q4-tp2': Deployment(Q4, 2, False),
    'v41-tp2-ep2': Deployment(V41, 2, True),
    'q4-tp8': Deployment(Q4, 8, False),
    'v41-tp8-ep8': Deployment(V41, 8, True),
}


def group_members(coordinator, rank, size):
    group = list(coordinator.ranks)
    local = coordinator.rank_in_group
    if (type(local) is not int or len(group) != size or len(set(group)) != size
            or any(type(r) is not int or r < 0 for r in group)
            or not 0 <= local < size or group[local] != rank):
        raise ValueError('SERVICE_GROUP_MEMBERSHIP')
    return group
