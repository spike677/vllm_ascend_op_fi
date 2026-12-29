"""Reviewed reader routing for an observed eager deployment, not absence tests."""
from .environment import fingerprint
from .foundation_binding import require

SOURCES={
    'forward_impl':('vllm_ascend.attention.attention_v1','AscendAttentionBackendImpl.forward_impl',
        '4ba903ee8afb23012e78870034b1280039ccf81edb41b8e16f00e6e5bbc4c076'),
    'using_paged_attention':('vllm_ascend.attention.utils','using_paged_attention',
        'd75af6df78f5e68079f9696a58779cefa364df7049c5de00ca6f225b24d7ce26'),
}


def reader_routes(facts):
    require(facts.get('complete') is True,'KV_READER_ROUTE_FACTS_INCOMPLETE')
    rows=facts.get('functions',[])
    require(len(rows)==len(SOURCES) and {r['name'] for r in rows}==set(SOURCES),
        'KV_READER_ROUTE_FUNCTIONS')
    for r in rows:
        require((r.get('module'),r.get('qualname'),r.get('source_sha256'))==SOURCES[r['name']],
            'KV_READER_ROUTE_SOURCE_UNREVIEWED')
    # In this reviewed selector, all earlier exits select FIA except the
    # large-head fallback. The graph mode check then returns False for every
    # runtime shape, so short requests are not used to exclude a long route.
    require(facts.get('large_head_fallback')==512 and type(facts.get('head_size')) is int
        and facts['head_size']>0 and facts['head_size']!=512,'KV_READER_HEAD_ROUTE_UNREVIEWED')
    require(facts.get('enforce_eager') is True
        and facts.get('graph_mode_type')=='vllm.config.compilation.CUDAGraphMode'
        and facts.get('graph_mode_name')=='NONE','KV_READER_REQUIRES_EAGER')
    proof=dict(routes=['C18'],excluded_route='C19',reason='ACTUAL_REVIEWED_SELECTOR_FALSE_FOR_ALL_SHAPES',
        facts_sha256=fingerprint(facts),binding_granted=False)
    return dict(proof,sha256=fingerprint(proof))
