"""Observe actual reader branch inputs and functions; never select a binding."""
import hashlib
import inspect
import pathlib


def collect(impl, forward):
    facts=dict(complete=False,binding_granted=False,functions=[])
    refs=[];sources=[]
    try:
        selector=forward.__globals__.get('using_paged_attention')
        if not inspect.isfunction(selector):raise ValueError('KV_ROUTE_SELECTOR_REQUIRED')
        module=inspect.getmodule(selector)
        if module is None or getattr(module,selector.__name__,None) is not selector:
            raise ValueError('KV_ROUTE_SELECTOR_REPLACED')
        config=impl.vllm_config
        mode=config.compilation_config.cudagraph_mode
        facts.update(head_size=impl.head_size,sliding_window=impl.sliding_window,
            speculative_config_absent=config.speculative_config is None,
            enforce_eager=config.model_config.enforce_eager,
            graph_mode_type=type(mode).__module__+'.'+type(mode).__qualname__,
            graph_mode_name=mode.name,
            large_head_fallback=selector.__globals__.get('FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE'))
        for fn,name in ((forward,'forward_impl'),(selector,'using_paged_attention')):
            path=inspect.getsourcefile(fn)
            if path is None:raise ValueError('KV_ROUTE_SOURCE_REQUIRED')
            row=dict(name=name,module=fn.__module__,qualname=fn.__qualname__,source_path=path,
                source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest())
            facts['functions'].append(row);sources.append(row)
        refs.append((module,selector.__name__,selector,None))
        facts['complete']=True
    except (AttributeError,OSError,TypeError,ValueError) as error:
        facts['reason']=str(error)
    return facts,refs,sources
