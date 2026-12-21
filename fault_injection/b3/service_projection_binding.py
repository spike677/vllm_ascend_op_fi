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
from .service_projection_plan import check, geometry, installed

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


def artifacts(folder, expected):
    """Hash small identity documents once. No tensor shard or remote lookup."""
    check(isinstance(folder,(str,Path)) and str(folder) and Path(folder).is_dir(), 'METADATA_LOCAL')
    path = Path(folder)
    check({k for k in FILES if (path/k).is_file()} == set(expected), 'METADATA_SET')
    for k, digest in expected.items():
        with (path/k).open('rb') as f:
            check(sha256_file(f)==digest, 'METADATA_DRIFT_'+k)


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
    if model=='q4' and text_type=='qwen4_exp_text':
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


def layer_root(model, count):
    roots = []
    for name in ROOTS:
        try:
            obj = model.get_submodule(name)
        except (KeyError, AttributeError):
            continue
        roots.append((name,obj))
    check(len(roots)==1 and len(roots[0][1])==count, 'ROOT_OR_LAYER_COUNT')
    return roots[0][0]


def _projection_path(model, prefix, layer, role):
    base = f"{prefix}.{layer}"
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


def path_for(model, prefix, layer, role, *, parents=None):
    # Reuse the fusion lookup. A new parent can keep both physical tensors
    # while changing which entry prepares or consumes the shared packet.
    path,split,current=_projection_path(model,prefix,layer,role)
    if current and parents is not None:
        check(len(parents)==len(current) and all(a is b for a,b in zip(parents,current)),
              'QSA_OWNER_CHANGED')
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

    def check_live(self,model,prefix):
        path,split = path_for(model,prefix,self.layer,self.role,parents=self.parents)
        check((path,split)==(self.path,self.split),'FUSION_CHANGED')
        module = model.get_submodule(path)
        check(all(a is b for a,b in zip(self.methods,method_stamp(module),strict=True)), 'METHOD_CHANGED')
        now = list(tensors(module,self.role=='experts'))
        check(len(now)==len(self.pointers) and all(a==b and x is y and stamp==slot_layout(b,y)
              for (a,x,stamp),(b,y) in zip(self.pointers,now,strict=True)), 'STORAGE_CHANGED')


def pin(model,prefix,layer,role):
    path,split,parents = _projection_path(model,prefix,layer,role)
    module=model.get_submodule(path)
    methods=method_stamp(module)
    check(methods[2] is not None and callable(methods[3]),'QUANT_METHOD')
    entries=tuple((key,val,slot_layout(key,val)) for key,val in tensors(module,role=='experts'))
    fields={key.split('.')[0] for key,_,_ in entries}
    if role=='experts':
        check(all({k+'_weight',k+'_weight_list','cann_mega_moe_'+k+'_weight_list'} & fields
                  for k in ('w13','w2')),
              'PACKED_EXPERT_LAYOUT')
    else:
        check({'weight','weight_scale'}<=fields, 'LINEAR_LAYOUT')
        if split:
            check(module.weight.ndim==2 and module.weight.shape[1]==sum(split), 'QSA_FOURTH_SLICE')
    return Pinned(role,layer,path,split,methods,entries,parents)


def stamp(identity):
    return fingerprint({k:identity.get(k) for k in ('boot','rank','tp','ep','replica','runtime','profile',
                                                    'hardware','versions','software')})


class BoundInventory:
    """One boot and loader generation. Physical aliases are conservative closures."""
    def __init__(self,runner,identity,epoch,manifest,plan):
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
        self.expert_formats=frozenset(f['format'] for f in plan['families'] if f['role']=='experts')
        self.text_type=getattr(runner.vllm_config.model_config.hf_text_config,'model_type',None)
        self.config_digest=fingerprint(effective_geometry(self.profile,self.geometry,self.text_type))
        self.model_source=str(getattr(runner.vllm_config.model_config,'model',''))
        self.load_format=_load_format(runner)
        self.prefix=layer_root(self.model,self.geometry['num_hidden_layers'])
        self.pins={}
        self.rejected={}
        self.logical={}
        self.links=plan['sharing']
        self.revoked=False
        storage=defaultdict(set)
        for family in plan['families']:
            role=family['role']
            for layer in family['layers']:
                key=(role,layer)
                check(key not in self.logical, 'DUPLICATE_ROLE')
                self.logical[key]=f'{self.prefix}.{layer}.'+SUFFIX[role]
                try:
                    entry=pin(self.model,self.prefix,layer,role)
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

    def invalidate(self):
        self.revoked=True
        self.pins.clear()
        self.aliases.clear()
        self.model=None

    def check_generation(self,runner,identity,epoch):
        check(not self.revoked,'REVOKED')
        check(runner.model is self.model and self.identity==stamp(identity)
              and self.load_format==_load_format(runner) and type(self.epoch) is type(epoch)
              and self.epoch==epoch
              and self.model_source==str(getattr(runner.vllm_config.model_config,'model',''))
              and getattr(runner.vllm_config.model_config.hf_text_config,'model_type',None)==self.text_type
              and fingerprint(geometry(self.profile,runner.vllm_config.model_config.hf_text_config))
              ==self.config_digest,
              'GENERATION_DRIFT')

    def view(self,runner,identity,epoch,*,layers=None,module_glob=None):
        check(not self.revoked,'REVOKED')
        try:
            self.check_generation(runner,identity,epoch)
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
        return dict(manifest=self.digest, selection=selection, binding=closure, profile=self.profile,
                    artifact_scope=self.scope,
                    binding_ns=self.binding_ns,
                    declared=len(self.logical), selected=len(records),
                    referenced=sum(k in self.pins for k in selected),
                    modules=len({self.pins[k].path for k in selected if k in self.pins}),
                    records=records, sharing=self.links, calls_observed=False,
                    executable=False, qualification_granted=False)


def _load_format(runner):
    return getattr(getattr(runner.vllm_config,'load_config',None),'load_format',None)


def bind(runner,identity,epoch,*,development_dummy=False):
    digest, doc = installed()
    role=identify(runner)
    check(role in (Q4,V41),'UNKNOWN_MODEL')
    model='q4' if role is Q4 else 'v41'
    if development_dummy:
        check(model=='v41' and _load_format(runner)=='dummy'
              and 'v41_dummy' in doc.get('development',{}), 'DUMMY_ONLY')
        plan=doc['development']['v41_dummy']
    else:
        check(_load_format(runner)!='dummy','DUMMY_EXPLICIT_ONLY')
        plan=doc['models'][model]
    model_config=runner.vllm_config.model_config
    check(plan['model']==model,'MODEL_ROLE')
    verify_geometry(model,plan['geometry'],model_config.hf_text_config)
    artifacts(model_config.model,plan['metadata'])
    return BoundInventory(runner,identity,epoch,digest,plan)
