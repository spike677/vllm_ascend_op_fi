"""Best-effort KV metadata. Only emit bounded, JSON-safe, allowlisted fields."""

_MULTI = ('MultiConnector', 'AscendMultiConnector')
_FLAGS = ('use_layerwise', 'enable_lookup', 'save_decode_cache', 'consumer_is_to_load',
          'consumer_is_to_put', 'load_async', 'need_truncate', 'use_gva')
_MAX_CHILDREN = 16


def label(obj):
    return type(obj).__name__ if obj is not None else None


def _children(items, describe, warnings, depth):
    if not isinstance(items, (tuple, list)) or not items or depth >= 2:
        warnings.add('connector_children')
        return []
    if len(items) > _MAX_CHILDREN:
        warnings.add('connector_children')
    return [describe(item, warnings, depth + 1) for item in items[:_MAX_CHILDREN]]


def config(cfg, warnings, depth=0):
    # Never serialize connector kwargs, endpoints, identifiers or exception text.
    out = dict(connector=None, role=None)
    try:
        read = cfg.get if isinstance(cfg, dict) else lambda key: getattr(cfg, key, None)
        for key in ('connector', 'role'):
            value = read('kv_' + key)
            if type(value) is str and value and len(value) <= 128:
                out[key] = value
            else:
                warnings.add('connector_config')
        args = read('kv_connector_extra_config')
        if args is None:
            args = {}
        if not isinstance(args, dict):
            warnings.add('connector_config')
            return out
        for key in _FLAGS:
            flag = args.get(key)
            if type(flag) is bool:
                out[key] = flag
        backend = args.get('backend')
        if type(backend) is str and backend.lower() == 'mooncake':
            out['backend'] = 'mooncake'
        if out['connector'] in _MULTI:
            out['children'] = _children(args.get('connectors'), config, warnings, depth)
    except Exception:
        warnings.add('connector_config')
    return out


def loaded(connector, warnings, depth=0):
    out = dict(connector=label(connector), worker=None)
    try:
        out['worker'] = label(getattr(connector, 'connector_worker', None))
        nested = getattr(connector, '_connectors', None)
        if nested is None:
            nested = getattr(connector, 'sub_connectors', None)
        if nested is not None or out['connector'] in _MULTI:
            out['children'] = _children(nested, loaded, warnings, depth)
        elif out['worker'] is None:
            warnings.add('connector_worker')
    except Exception:
        warnings.add('connector_details')
    return out
