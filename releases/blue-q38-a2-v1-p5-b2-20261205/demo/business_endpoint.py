"""Resolve the B.2 per-mechanism business route for delivery tools."""
import json
from pathlib import Path
from urllib.parse import urlsplit


def endpoint(ready,mechanism,resolve):
    ready=json.loads(Path(ready).read_bytes()) if not isinstance(ready,dict) else ready
    control=resolve(mechanism)
    if ready['product_sockets'].get(mechanism)!=control['socket']:
        raise ValueError('READY_CONTROL_GENERATION_MISMATCH')
    route=(ready['business_routes'][mechanism] if 'business_routes' in ready else
           dict(transport=ready['inference_transport'],endpoint=ready['business_api']))
    if route['transport']=='HOST_UNIX_PROXY':
        http=resolve(mechanism,endpoint='inference')
        if http['socket']!=route['endpoint']:raise ValueError('READY_INFERENCE_SOCKET_MISMATCH')
        return dict(curl=['--unix-socket',http['socket']],url='http://localhost/v1/completions',audit=http['socket'],transport=route['transport'])
    if route['transport']!='DIRECT_VLLM_HTTP':raise ValueError('UNKNOWN_BUSINESS_TRANSPORT')
    base=route['endpoint'].rstrip('/');parsed=urlsplit(base)
    if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('INVALID_BUSINESS_API_ENDPOINT')
    endpoints=control['service'].get('endpoints',{})
    audit=resolve(mechanism,endpoint='control_status' if 'control_status' in endpoints else 'inference')['socket']
    return dict(curl=[],url=base+'/v1/completions',audit=audit,transport=route['transport'])
