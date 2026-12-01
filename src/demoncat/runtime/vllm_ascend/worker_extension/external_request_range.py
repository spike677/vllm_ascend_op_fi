"""Explicit range for the BLUE row38 trial; registration grants no qualification.

Only trusted source-pinned ExternalSite registration can select this range.
Built-ins, other external sites and deployment/user JSON cannot opt into it.
"""
from .serving_context import require

ROW38_16_TOKEN_SITES = frozenset((
    'external.row38_entry_int8', 'external.row38_hccl_int8',
))


def generation_limit(spec):
    # Legacy specs have only the original four-token range, never sixteen.
    value = getattr(spec, 'max_generation_tokens', 4)
    require(type(value) is int and value in (4, 16), 'EXTERNAL_GENERATION_RANGE_UNREVIEWED')
    if value == 16:
        require(spec.mechanism in ROW38_16_TOKEN_SITES
                and spec.stage == 'model' and spec.region_kind == 'transient',
                'EXTERNAL_16_TOKEN_SITE_UNREVIEWED')
    return value
