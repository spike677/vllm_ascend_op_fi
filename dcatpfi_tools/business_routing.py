"""B.2 routes: persistent sites retain the trusted serial host ingress."""
def routes(names, *, measured):
    from .serving_config import persistent_names
    persistent=persistent_names()
    return {name:('HOST_UNIX_PROXY' if not measured or name in persistent
                  else 'DIRECT_VLLM_HTTP') for name in names}


def allow_host_request(route_map, active_name):
    if 'HOST_UNIX_PROXY' not in route_map.values():
        raise ValueError('USE_VLLM_BUSINESS_API')
    if active_name is not None and route_map.get(active_name)!='HOST_UNIX_PROXY':
        raise ValueError('ACTIVE_MECHANISM_USES_VLLM_BUSINESS_API')
