"""Live sources for the existing C15 private reference and writer chain."""
import hashlib
import importlib
import inspect
import pathlib
from .foundation_binding import require

PINNED={'rope':'483ab69f4fe39d897cdc4d5fa0ea82c2216148c551dff2484c014552df893811',
    'primitives':'f7ebe0a92337b8925e092f3da0905d88ce8de43d2deb3ece0da0fae8a87c89ae',
    'runtime':'3791ea20219c0fb200fef4becb186462c4e2e087aca99de59f5213ef6154b468',
    'split_qkv_rmsnorm_mrope':'ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d'}


def fact(fn):
    require(inspect.isfunction(fn),'PRE_ROPE_SOURCE_FUNCTION')
    path=inspect.getsourcefile(fn);require(path is not None,'PRE_ROPE_SOURCE_REQUIRED')
    key=pathlib.Path(path).stem;digest=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    require(key in PINNED and digest==PINNED[key],'PRE_ROPE_SOURCE_UNREVIEWED')
    return dict(name=fn.__qualname__,module=fn.__module__,source_path=path,source_sha256=digest)


def collect(runtime,parents):
    from . import rope,primitives
    from .rope_contracts import validate_parent,geometry
    from .module_contracts import function_identity
    kernel=importlib.import_module('vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope')
    refs=[];sources=[];layouts={};cache_refs={}
    for obj,name in ((rope.RopeMode,'__torch_dispatch__'),(primitives,'key_quant'),
            (kernel,'triton_split_qkv_rmsnorm_mrope')):
        fn=getattr(obj,name);sources.append(fact(fn));refs.append((obj,name,fn,None))
    for site,parent in parents.items():
        require(rope.multimodal_branch(parent),'PRE_ROPE_PARENT_BRANCH_UNOBSERVED')
        original=validate_parent(runtime,parent)
        refs.append((type(parent),'forward',original.__func__,None))
        path=inspect.getsourcefile(original.__func__)
        require(path is not None,'PRE_ROPE_PARENT_SOURCE_REQUIRED')
        sources.append(dict(site=site,kind='original_parent',name=original.__qualname__,
            source_path=path,source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
        parent_refs,parent_sources=function_identity(parent);refs.extend(parent_refs)
        layouts[site]=geometry(parent);cache_refs[site]=parent.rotary_emb.cos_sin_cache
        for row in parent_sources:sources.append(dict(row,site=site,kind='parent'))
    writers=[]
    for obj,name,fn in runtime.kv_dispatchers:
        if name not in ('reshape_and_cache','do_kv_cache_update'):continue
        kw=getattr(fn,'__kwdefaults__',{}) or {};site=kw.get('_site')
        require(site in parents and kw.get('_impl') is obj and getattr(obj,name) is fn
            and fn.__qualname__=='Runtime._install_kv_dispatchers.<locals>.writer',
            'PRE_ROPE_RUNTIME_WRITER_IDENTITY')
        row=fact(fn);row.update(site=site,method=name);sources.append(row)
        refs.append((obj,name,fn,None));writers.append((site,name))
    require(set(writers)=={(site,name) for site in parents for name in ('reshape_and_cache','do_kv_cache_update')}
        and len(writers)==2*len(parents),'PRE_ROPE_WRITER_COVERAGE')
    return refs,sources,layouts,cache_refs


def check_objects(parents,layouts,caches):
    from .rope_contracts import geometry
    require(set(parents)==set(layouts)==set(caches),'PRE_ROPE_PARENT_COVERAGE_CHANGED')
    for site,parent in parents.items():
        require(parent.rotary_emb.cos_sin_cache is caches[site] and geometry(parent)==layouts[site],
            'PRE_ROPE_CACHE_OR_LAYOUT_CHANGED')
