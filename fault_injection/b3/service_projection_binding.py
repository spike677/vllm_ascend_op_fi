"""Read-only, per-Worker expansion of the installed projection inventory.

No write, wrapper, activation grant or source discovery. All paths are owned
by the adapter. The checkpoint can supply metadata, never code or callbacks.
"""
from collections import defaultdict
from dataclasses import dataclass
from fnmatch import fnmatchcase
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from .environment import fingerprint
from .service_admission import identify
from .service_expert_storage import FIELDS, MARKERS
from .service_profiles import Q4, V41
from .service_projection_plan import COMMON, FIELDS as MODEL_FIELDS, check, geometry, installed

ROOTS = ('language_model.model.layers', 'model.layers', 'layers')
SUFFIX = {
    'qkv':'self_attn.qkv_proj',
    'qsa_index':'self_attn.indexer.index_qk_proj',
    'query':'self_attn.wq_b',
    'index_query':'self_attn.indexer.wq_b',
    'shared_gate_up':'mlp.shared_experts.gate_up_proj',
    'shared_down':'mlp.shared_experts.down_proj',
    'experts':'mlp.experts.routed_experts',
}
LINEAR = ('weight','weight_scale','weight_offset','weight_scale_fp32','scale_bias')
EXPERT = FIELDS + ('ascend_expert_map',)
FILES = ('config.json','quant_model_description.json','quant_model_weights.safetensors.index.json',
         'model.safetensors.index.json','quantization_recipe.yaml')


def metadata_observed(folder, expected):
    """Local, bounded, optional evidence. Never open weight shards or follow links."""
    observed = {}
    if not isinstance(folder, (str, Path)) or not str(folder):
        return observed
    for k in FILES:
        path = Path(folder) / k
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 << 20:
                continue
            with path.open('rb') as f:
                observed[k] = sha256_file(f)
        except (OSError, ValueError):
            continue
    return observed


def metadata_audit(expected, observed):
    return {k: ('missing' if k not in observed else
                'matched' if observed[k] == expected.get(k) else 'diff')
            for k in sorted(expected.keys() | observed.keys())}


def artifacts(folder, expected, *, audit_config=False):
    """Strict archival replay only. Active deployments use metadata_observed."""
    check(isinstance(folder,(str,Path)) and str(folder) and Path(folder).is_dir(), 'METADATA_LOCAL')
    path = Path(folder)
    check({k for k in FILES if (path/k).is_file()} == set(expected), 'METADATA_SET')
    observed = {}
    for k, digest in expected.items():
        with (path/k).open('rb') as f:
            observed[k] = sha256_file(f)
            if not (audit_config and k == 'config.json'):
                check(observed[k]==digest, 'METADATA_DRIFT_'+k)
    return observed


def sha256_file(f):
    h = sha256()
    for chunk in iter(lambda:f.read(1024*1024), b''):
        h.update(chunk)
    return h.hexdigest()


def effective_geometry(model, declared, text_type):
    """Apply only the verified loader conversion to the release metadata.

    Qwen4MoeConfig.from_dict selects Qwen4ExpTextConfig. Its __post_init__
    changes checkpoint full_attention entries into indexed_attention. Never
    normalize the observed sequence or accept a partial conversion.
    """
    from .bindings.adapters import adapter_for
    adapter = adapter_for(model)
    if adapter and adapter.projection is Q4 and text_type=='qwen4_exp_text':
        layers=declared['layer_types']
        check(len(layers)==declared['num_hidden_layers'] and
              all(k in ('full_attention','linear_attention') for k in layers)
              and 'full_attention' in layers and declared['indexer_n_heads']>0,
              'QSA_DECLARATION')
        return dict(declared,layer_types=[
            'indexed_attention' if k=='full_attention' else k for k in layers])
    return declared


def geometry_delta(expected,observed):
    """Compare only fields required for the calling role, preserving order and scalar types."""
    return [key for key in observed if fingerprint([observed[key]])!=fingerprint([expected[key]])]


def verify_geometry(model,declared,text):
    expected=effective_geometry(model,declared,getattr(text,'model_type',None))
    observed=geometry(model,text)
    different=geometry_delta(expected,observed)
    check(not different,'CONFIG_MISMATCH '+','.join(different))
    return observed


def layer_root(model, count, *, candidates=ROOTS):
    roots = []
    for name in candidates:
        try:
            obj = model.get_submodule(name)
        except (KeyError, AttributeError):
            continue
        roots.append((name,obj))
    check(len(roots)==1 and len(roots[0][1])==count, 'ROOT_OR_LAYER_COUNT')
    return roots[0][0]


@dataclass(frozen=True)
class _Location:
    capability: str
    suffix: str


def _projection_path(model, prefix, layer, role, location=None):
    base = f"{prefix}.{layer}"
    if location:
        # Independent linears may use another semantic name and path. The
        # joint QSA capability depends on its reviewed parent and indexer.
        if location.capability not in ('qkv','qsa_index'):
            path = base+'.'+location.suffix
            return path, None, (model.get_submodule(base), model.get_submodule(path.rsplit('.',1)[0]))
        check(role==location.capability and location.suffix==SUFFIX[role],'QSA_OWNER_PATH')
    if role in ('qkv','qsa_index'):
        owner = model.get_submodule(base+'.self_attn')
        fused = getattr(owner,'fuse_indexer_projection',None)
        check(type(fused) is bool,'QSA_FUSION_UNKNOWN')
        if fused:
            check(getattr(owner.indexer,'index_qk_proj',None) is None
                  and type(owner.main_qkv_size) is int and owner.main_qkv_size>0
                  and type(owner.index_qk_size) is int and owner.index_qk_size>0,
                  'QSA_FUSED_GEOMETRY')
            return base+'.'+SUFFIX['qkv'], (owner.main_qkv_size,owner.index_qk_size), (owner,owner.indexer)
        return base+'.'+SUFFIX[role], None, (owner,getattr(owner,'indexer',None))
    return base+'.'+SUFFIX[role], None, ()


def path_for(model, prefix, layer, role, *, parents=None, location=None):
    # Reuse the fusion lookup. A new parent can keep both physical tensors
    # while changing which entry prepares or consumes the shared packet.
    path,split,current=_projection_path(model,prefix,layer,role,location)
    if current and parents is not None:
        check(len(parents)==len(current) and all(a is b for a,b in zip(parents,current)),
              'QSA_OWNER_CHANGED' if not location or location.capability in ('qkv','qsa_index')
              else 'OWNER_CHANGED')
    return path,split


def method_stamp(obj):
    q = getattr(obj,'quant_method',None)
    inner = getattr(q,'quant_method',None)
    def fn(x,k):
        value = getattr(x,k,None)
        return getattr(value,'__func__',value)
    return (obj,fn(obj,'forward'),q,fn(q,'apply'),inner,fn(inner,'apply'))


def tensors(obj, expert):
    for key in EXPERT if expert else LINEAR:
        value = getattr(obj,key,None)
        if value is None:
            continue
        if isinstance(value,(tuple,list)):
            if expert:
                check(value,'EMPTY_EXPERT_LIST')
            for i,x in enumerate(value):
                yield key+'.'+str(i),x
        else:
            yield key,value


def slot_layout(name,value):
    # The fused MC2 contract uses an empty FP32 CPU sentinel for each absent
    # bias. Keep it pinned for replacement detection but never claim storage.
    if name in (k+'.0' for k in MARKERS):
        import torch
        if isinstance(value,torch.Tensor) and value.numel()==0:
            check(value.device.type=='cpu' and value.dtype==torch.float32 and
                  tuple(value.shape)==(0,) and value.untyped_storage().nbytes()==0,
                  'BAD_FUSED_BIAS_MARKER')
            return ('cpu',0,0,0,(0,),(1,),str(value.dtype),None)
    return layout(value)


def layout(value):
    """Metadata only. Neither sample nor transfer a weight during binding."""
    import torch
    check(isinstance(value,torch.Tensor) and not value.is_meta and value.numel()>0, 'UNMATERIALIZED')
    storage=value.untyped_storage()
    check(storage.data_ptr()>0 and storage.nbytes()>0,'STORAGE')
    try:
        version = value._version
    except RuntimeError:
        # Inference tensors have no version counters. Never infer in-place
        # reload safety from their pointer. The loader must advance the epoch.
        version = None
    return (str(value.device),storage.data_ptr(),storage.nbytes(),value.storage_offset(),
            tuple(value.shape),tuple(value.stride()),str(value.dtype),version)


@dataclass(frozen=True)
class Pinned:
    role: str
    layer: int
    path: str
    split: tuple | None
    methods: tuple
    pointers: tuple
    parents: tuple = ()
    location: _Location | None = None

    def check_live(self,model,prefix):
        path,split = path_for(model,prefix,self.layer,self.role,parents=self.parents,location=self.location)
        check((path,split)==(self.path,self.split),'FUSION_CHANGED')
        module = model.get_submodule(path)
        check(all(a is b for a,b in zip(self.methods,method_stamp(module),strict=True)), 'METHOD_CHANGED')
        capability = self.location.capability if self.location else self.role
        now = list(tensors(module,capability=='experts'))
        check(len(now)==len(self.pointers) and all(a==b and x is y and stamp==slot_layout(b,y)
              for (a,x,stamp),(b,y) in zip(self.pointers,now,strict=True)), 'STORAGE_CHANGED')


def pin(model,prefix,layer,role,*,location=None):
    path,split,parents = _projection_path(model,prefix,layer,role,location)
    module=model.get_submodule(path)
    methods=method_stamp(module)
    check(methods[2] is not None and callable(methods[3]),'QUANT_METHOD')
    capability = location.capability if location else role
    entries=tuple((key,val,slot_layout(key,val)) for key,val in tensors(module,capability=='experts'))
    fields={key.split('.')[0] for key,_,_ in entries}
    if capability=='experts':
        check(all({k+'_weight',k+'_weight_list','cann_mega_moe_'+k+'_weight_list'} & fields
                  for k in ('w13','w2')),
              'PACKED_EXPERT_LAYOUT')
    else:
        check({'weight','weight_scale'}<=fields, 'LINEAR_LAYOUT')
        if split:
            check(module.weight.ndim==2 and module.weight.shape[1]==sum(split), 'QSA_FOURTH_SLICE')
    return Pinned(role,layer,path,split,methods,entries,parents,location)


def stamp(identity):
    keys=('boot','rank','tp','ep','replica','runtime','profile','hardware','versions','software')
    if 'model_release' in identity:
        keys+=('model_release',)
    return fingerprint({k:identity.get(k) for k in keys})


def _live_geometry(profile, text):
    if profile in MODEL_FIELDS:
        return geometry(profile, text)
    # An additional read-only profile may declare the common geometry only.
    # It does not inherit QSA loader conversions or MLA compression semantics.
    values = {k:getattr(text,k,None) for k in COMMON}
    check(all(type(n) is int and n > 0 for n in values.values()), 'MODEL_SHAPE')
    return values


def _family(config):
    outer = config.hf_config
    return (type(outer),type(config.hf_text_config),getattr(outer,'model_type',None),
            tuple(getattr(outer,'architectures',None) or ()))


class BoundInventory:
    """One boot and loader generation. Physical aliases are conservative closures."""
    def __init__(self,runner,identity,epoch,manifest,plan,*,selection=None):
        start=perf_counter_ns()
        self.model=runner.model
        self.digest=manifest
        self.profile=plan['model']
        self.scope=plan['scope']
        self.producer_binding=plan.get('producer_binding')
        self.declaration=plan
        self.binding_groups=plan.get('binding_groups',())
        self.epoch=epoch
        self.identity=stamp(identity)
        self.geometry=plan['geometry']
        self._selection=selection
        self._service_model=None
        locations={}
        self._roots=ROOTS
        if selection is not None:
            paths=selection.document['paths']
            self._roots=tuple(paths['roots'])
            locations={role:_Location(cap,paths['suffixes'][role])
                       for role,cap in paths['capabilities'].items()}
            self._family=_family(runner.vllm_config.model_config)
        expert_roles={k for k,v in locations.items() if v.capability=='experts'} if locations else {'experts'}
        self.expert_formats=frozenset(f['format'] for f in plan['families'] if f['role'] in expert_roles)
        self.text_type=getattr(runner.vllm_config.model_config.hf_text_config,'model_type',None)
        self.config_digest=fingerprint(effective_geometry(self.profile,self.geometry,self.text_type))
        self.model_source=str(getattr(runner.vllm_config.model_config,'model',''))
        self.load_format=_load_format(runner)
        self.prefix=layer_root(self.model,self.geometry['num_hidden_layers'],candidates=self._roots)
        self._root=self.model.get_submodule(self.prefix) if selection is not None else None
        self.pins={}
        self.reference_points={}
        self.reference_axis=()
        self.rejected={}
        self.logical={}
        self.links=plan['sharing']
        self.revoked=False
        storage=defaultdict(set)
        for family in plan['families']:
            role=family['role']
            location=locations[role] if selection is not None else None
            for layer in family['layers']:
                key=(role,layer)
                check(key not in self.logical, 'DUPLICATE_ROLE')
                self.logical[key]=f'{self.prefix}.{layer}.'+(location.suffix if location else SUFFIX[role])
                try:
                    entry=pin(self.model,self.prefix,layer,role,location=location)
                except (AttributeError,KeyError,ValueError,TypeError,RuntimeError) as exc:
                    self.rejected[key]=str(exc)[:160]
                    continue
                self.pins[key]=entry
                for label,_,info in entry.pointers:
                    if label!='ascend_expert_map' and info[2]:
                        storage[info[:2]].add(key)
        self.aliases={k:set() for k in self.pins}
        for owners in storage.values():
            for k in owners:
                self.aliases[k].update(owners)
        self.binding_ns=perf_counter_ns()-start

    def bind_reference_norm(self,runner,selection):
        """Pin only declared modules. This reference inventory cannot install a hook."""
        from .service_layer_roles import reference_norm, text_axis
        from .service_text import _call
        cfg=selection.document['layer_roles']
        _,kinds=text_axis(runner,self.profile,layer_roles=cfg)
        check(tuple(cfg['axis'])==kinds, 'LAYER_AXIS_UNVERIFIED')
        self.reference_axis=kinds
        writers={id(item.methods[0]) for item in self.pins.values()}
        readers=set()
        for paths in reference_norm(selection):
            producer,reader=(self.model.get_submodule(k) for k in paths)
            # Distinct producers can call the same rotary module.
            check(producer is not reader and id(producer) not in writers and
                  id(producer) not in readers and id(reader) not in writers, 'LAYER_POINT_ALIAS')
            _call(producer.forward,'x')
            _call(reader.forward,'positions','query','key')
            writers.add(id(producer))
            readers.add(id(reader))
            self.reference_points[paths]=(producer,reader,producer.forward,reader.forward)
        check(self.reference_points,'LAYER_POINT_MISSING')

    def invalidate(self):
        self.revoked=True
        self.reference_points.clear()
        self.pins.clear()
        self.aliases.clear()
        self.model=None
        self._root=None

    def check_generation(self,runner,identity,epoch,*,selection=None):
        check(not self.revoked,'REVOKED')
        # The execution path calls without a selection and cannot reuse a
        # separately reviewed, read-only inventory (or vice versa).
        if self._service_model is not None:
            from .service_model_manifest import service
            check(selection is None and service() is self._service_model
                  and identity.get('model_release')==self._service_model.receipt,'SELECTION_DRIFT')
            selection=self._service_model.release
        check(selection is self._selection,'SELECTION_DRIFT')
        if selection is not None:
            check(selection.family==self.profile and selection.digest==self.digest and
                  _family(runner.vllm_config.model_config)==self._family and
                  layer_root(runner.model,self.geometry['num_hidden_layers'],candidates=self._roots)==self.prefix
                  and runner.model.get_submodule(self.prefix) is self._root, 'SELECTION_DRIFT')
        check(runner.model is self.model and self.identity==stamp(identity)
              and self.load_format==_load_format(runner) and type(self.epoch) is type(epoch)
              and self.epoch==epoch
              and self.model_source==str(getattr(runner.vllm_config.model_config,'model',''))
              and getattr(runner.vllm_config.model_config.hf_text_config,'model_type',None)==self.text_type
              and fingerprint(_live_geometry(self.profile,runner.vllm_config.model_config.hf_text_config))
              ==self.config_digest,
              'GENERATION_DRIFT')

    def view(self,runner,identity,epoch,*,layers=None,module_glob=None,selection=None):
        check(not self.revoked,'REVOKED')
        try:
            self.check_generation(runner,identity,epoch,selection=selection)
            if self.reference_points:
                text=runner.vllm_config.model_config.hf_text_config
                check(self.reference_axis==tuple(text.layer_types),'LAYER_AXIS_UNVERIFIED')
                for (p,r),(producer,reader,forward,consume) in self.reference_points.items():
                    check(self.model.get_submodule(p) is producer and self.model.get_submodule(r) is reader
                          and producer.forward==forward and reader.forward==consume,'LAYER_POINT_DRIFT')
            for item in self.pins.values():
                item.check_live(self.model,self.prefix)
        except Exception:
            self.invalidate()
            raise
        return self._select(layers=layers,module_glob=module_glob)

    def _select(self,*,layers=None,module_glob=None):
        check(not self.revoked,'REVOKED')
        if layers is not None:
            check(isinstance(layers,(tuple,list)) and layers and all(type(i) is int for i in layers)
                  and set(layers)<={i for _,i in self.logical} and len(layers)==len(set(layers)), 'LAYERS')
        check(module_glob is None or type(module_glob) is str and module_glob, 'MODULE_FILTER')
        selected={k for k,path in self.logical.items() if (layers is None or k[1] in layers)
                  and (module_glob is None or fnmatchcase(path,module_glob))}
        check(selected,'NO_MATCH')
        if layers is not None:
            check(set(layers)=={k[1] for k in selected},'PARTIAL_LAYER_MATCH')
        check(all(self.aliases.get(k,set())<=selected for k in selected),'PARTIAL_STORAGE')
        records=[]
        for k in sorted(selected):
            entry=self.pins.get(k)
            row=dict(role=k[0],layer=k[1],logical=self.logical[k])
            if entry is None:
                row.update(reason=self.rejected[k])
            else:
                owner=entry.methods[0]
                row.update(path=entry.path, fused_widths=entry.split,
                           module=type(owner).__qualname__, method=type(entry.methods[2]).__qualname__,
                           aliases=sorted(self.aliases[k]-{k}),
                           unversioned=sorted(tag for tag,_,desc in entry.pointers if desc[-1] is None),
                           layout_sha256=fingerprint([(tag,desc) for tag,_,desc in entry.pointers]),
                           reason='RUNTIME_READER_AND_RESTORE_UNPROVEN')
            records.append(row)
        # Logical selection is comparable between ranks. Physical references
        # and process identity stay in the per-Worker witness.
        selection=fingerprint(dict(plan=self.digest,profile=self.profile,scope=self.scope,roles=sorted(selected)))
        closure=fingerprint(dict(epoch=self.epoch,identity=self.identity,selection=selection,records=records))
        # Distinct declared paths can resolve to one shared module. Preserve
        # the path count used in historical Worker reports for legacy binds.
        modules={id(self.pins[k].methods[0]) if self._selection is not None else self.pins[k].path
                 for k in selected if k in self.pins}
        return dict(manifest=self.digest, selection=selection, binding=closure, profile=self.profile,
                    artifact_scope=self.scope,
                    binding_ns=self.binding_ns,
                    declared=len(self.logical), selected=len(records),
                    referenced=sum(k in self.pins for k in selected),
                    modules=len(modules),
                    records=records, sharing=self.links, calls_observed=False,
                    executable=False, qualification_granted=False)


def _load_format(runner):
    return getattr(getattr(runner.vllm_config,'load_config',None),'load_format',None)


def bind_selected(runner,identity,epoch,selection):
    """Read-only preflight of one explicitly reviewed model declaration."""
    from .service_model_manifest import Selection
    check(type(selection) is Selection, 'SELECTION_REQUIRED')
    profile=selection.verify(runner)
    plan=selection.document['projection']
    check(identity.get('profile') in (profile, selection.family)
          and plan['model'] in (profile, selection.family), 'MODEL_ROLE')
    profile = selection.family
    plan = dict(plan, model=profile)
    check(_load_format(runner)!='dummy' and plan['scope']!='development_dummy','DUMMY_EXPLICIT_ONLY')
    rank=identity.get('rank')
    check(type(rank) is int and rank>=0 and type(identity.get('boot')) is str and identity['boot'], 'WORKER')
    groups=[identity.get('tp')]
    if identity.get('ep') is not None:
        groups.append(identity['ep'])
    for group in groups:
        check(isinstance(group,(list,tuple)) and all(type(r) is int and r>=0 for r in group)
              and rank in group and len(set(group))==len(group),'MEMBERS')
    config=runner.vllm_config.model_config
    text=config.hf_text_config
    if profile in MODEL_FIELDS:
        verify_geometry(profile,plan['geometry'],text)
    else:
        check(set(plan['geometry'])==set(COMMON)
              and not geometry_delta(plan['geometry'],_live_geometry(profile,text)), 'CONFIG_MISMATCH')
    from dcatpfi_tools.service_entry import _archive
    from .bindings.config import settings
    # Only an explicit, offline revision-1 replay checks the archived bytes.
    replay = _archive.get() is not None and selection.document['revision'] == 1 and not settings()
    metadata = (artifacts if replay else metadata_observed)(config.model,plan['metadata'])
    local=BoundInventory(runner,identity,epoch,selection.digest,plan,selection=selection)
    local.observed_metadata = metadata
    local.metadata_audit = metadata_audit(plan['metadata'],metadata)
    axes=selection.document['layer_roles']
    if axes:
        check(local.prefix==axes['root'],'SELECTION_LAYER_ROOT')
        if profile not in MODEL_FIELDS:
            local.bind_reference_norm(runner,selection)
    return local


def bind(runner,identity,epoch,*,development_dummy=False,selection=None):
    if selection is not None:
        check(not development_dummy,'DUMMY_EXPLICIT_ONLY')
        return bind_selected(runner,identity,epoch,selection)
    from .service_model_manifest import service
    active=service(check_request=True)
    if active is not None:
        check(not development_dummy and identity.get('model_release')==active.receipt,
              'SERVICE_RELEASE')
        local=bind_selected(runner,identity,epoch,active.release)
        local._service_model=active
        return local
    digest, doc = installed()
    role=identify(runner)
    check(role in (Q4,V41),'UNKNOWN_MODEL')
    from .bindings.adapters import family_for
    model = family_for(role)
    if development_dummy:
        check(role is V41 and _load_format(runner)=='dummy'
              and 'v41_dummy' in doc.get('development',{}), 'DUMMY_ONLY')
        plan=doc['development']['v41_dummy']
    else:
        check(_load_format(runner)!='dummy','DUMMY_EXPLICIT_ONLY')
        plan=doc['models'][model]
    model_config=runner.vllm_config.model_config
    check(plan['model']==model,'MODEL_ROLE')
    verify_geometry(model,plan['geometry'],model_config.hf_text_config)
    return BoundInventory(runner,identity,epoch,digest,plan)
