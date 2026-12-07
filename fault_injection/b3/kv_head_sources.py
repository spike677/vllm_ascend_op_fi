"""Collect actual QKV loader identity; this does not infer head ownership."""
import hashlib
import inspect
import pathlib


def collect(projection):
    facts=dict(complete=False,reason=None,parameters={},functions=[],binding_granted=False)
    refs=[];sources=[]
    if projection is None:
        facts['reason']='QKV_PROJECTION_MISSING';return facts,refs,sources
    facts['type']=type(projection).__module__+'.'+type(projection).__qualname__
    facts['mro']=[c.__module__+'.'+c.__qualname__ for c in type(projection).__mro__]
    facts['custom_op_absent']=getattr(projection,'custom_op',None) is None
    def function(fn,name):
        path=inspect.getsourcefile(fn)
        if path is None:raise ValueError('QKV_LOADER_SOURCE_REQUIRED')
        row=dict(name=name,module=fn.__module__,qualname=fn.__qualname__,source_path=path,
            source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest())
        facts['functions'].append(row);sources.append(row)
    try:
        function(type(projection).__init__,'qkv_constructor')
        refs.append((type(projection),'__init__',type(projection).__init__,None))
        for name,param in projection.named_parameters(recurse=False):
            fn=getattr(param,'weight_loader',None)
            fields={n:getattr(param,n,None) for n in
                ('output_dim','input_dim','packed_dim','pack_factor','is_sharded_weight','use_bitsandbytes_4bit')}
            facts['parameters'][name]=dict(shape=list(param.shape),dtype=str(param.dtype),fields=fields,
                loader_type=type(fn).__module__+'.'+type(fn).__qualname__,bound_to_projection=False)
            # No unwrapping arbitrary partials, plugins or callable objects.
            if not inspect.ismethod(fn) or fn.__self__ is not projection:
                facts['reason']='QKV_PARAMETER_LOADER_NOT_BOUND_TO_PROJECTION';continue
            method=fn.__func__.__name__
            if method not in ('weight_loader','weight_loader_v2') or fn.__func__ is not getattr(type(projection),method,None):
                facts['reason']='QKV_PARAMETER_LOADER_REPLACED';continue
            facts['parameters'][name].update(bound_to_projection=True,loader=method)
            refs.extend([(projection,name,param,None),(param,'weight_loader',fn.__func__,projection),
                (type(projection),method,fn.__func__,None)])
            function(fn.__func__,'parameter:'+name)
        facts['complete']=bool(facts['parameters']) and all(p['bound_to_projection'] for p in facts['parameters'].values())
        if not facts['parameters']:facts['reason']='QKV_PARAMETERS_MISSING'
    except (OSError,TypeError,ValueError) as error:
        facts['complete']=False;facts['reason']=str(error)
    return facts,refs,sources
