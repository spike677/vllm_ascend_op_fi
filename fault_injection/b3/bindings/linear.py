"""Bind declared branches to the current Worker, before creating a writer."""
from ..service_catalogue import COMPUTE_MODES
from dataclasses import dataclass
from functools import lru_cache
import ast
import inspect
import textwrap
import torch

from ..service_admission import location_identity, permit
from ..service_catalogue import CONTRACTS, SAMPLING_NAME
from ..service_projection import require
from ..service_snapshot_budget import Region
from .adapters import linear_release, check_branch
from .declarations import kv_partition, projection_paths, DYNAMIC
from .single import policy_for
from .registry import FLOAT_FORMATS


@lru_cache(maxsize=64)
def calls(fn):
    tree=ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return tuple(ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call))


def method(owner,key,needed):
    fn=getattr(owner,key)
    require(callable(fn) and getattr(fn,'__func__',None) is getattr(type(owner),key),
            'LINEAR_CALLABLE')
    require(set(needed)<=set(inspect.signature(fn).parameters),'LINEAR_SIGNATURE')
    return fn.__func__


def dimensions(g, family, width):
    part=family['partition']
    heads=kv_partition(g['num_attention_heads'],g['num_key_value_heads'],width,0)
    h,k,d=g['hidden_size'],g['intermediate_size'],g['head_dim']
    require(k%width==0,'LINEAR_SHARD')
    q,kv=heads['q']*d,heads['kv']*d
    if part=='q_k_v':
        return h,(q,kv,kv)
    if part=='gate_up':
        return h,(k//width,k//width)
    if part=='column':
        return h,(q,)
    return (q if family['components']==['o_proj'] else k//width),(h,)


def layout(module, shape, dynamic, fmt=None):
    k,parts=shape
    n=sum(parts)
    if fmt in FLOAT_FORMATS:
        from .a5_projection import validate
        validate(module,k,n,fmt)
        if len(parts)>1:
            require(list(module.output_partition_sizes) in (list(parts),[n]),'LINEAR_PARTITIONS')
        return
    w=module.weight
    require(not w.requires_grad and
            tuple(w.shape)==((k,n) if dynamic else (n,k)) and
            w.dtype==(torch.int8 if dynamic else torch.bfloat16), 'LINEAR_LAYOUT')
    if dynamic:
        bf,fp,z=module.weight_scale,module.weight_scale_fp32,module.weight_offset
        require(all(t.shape==(n,) and t.device==w.device and not t.requires_grad and
                    t.is_contiguous() for t in (bf,fp,z)) and bf.dtype==z.dtype==torch.bfloat16
                and fp.dtype==torch.float32 and torch.equal(fp,bf.float()) and
                bool(torch.isfinite(fp).all()),'W8A8_SCALE')
        require(bool(torch.isfinite(z).all()), 'W8A8_OFFSET_NONFINITE')
    if len(parts)>1:
        require(list(module.output_partition_sizes) in (list(parts),[n]), 'LINEAR_PARTITIONS')


def operand_regions(items,mode):
    fields=('weight',) if mode=='weight' else ('weight_scale','weight_scale_fp32')
    result=[]
    for path,obj in items:
        from .a5_projection import fields as float_fields, floating
        float_mode=floating(obj)
        for key in (float_fields(obj,mode) if float_mode else fields):
            t=getattr(obj,key)
            storage=t.untyped_storage()
            require((t.is_contiguous() or float_mode) and not t.requires_grad and not t.storage_offset(),
                    'PERSISTENT_LAYOUT')
            result.append(Region(path+'.'+key,storage.data_ptr(),t.numel()*t.element_size(),
                                 ('a5_float' if float_mode else str(t.dtype).split('.')[-1]),mode,0,storage.nbytes()))
    return result


def match_dynamic(m, dynamic):
    if dynamic:
        from .a5_projection import floating, scheme as live
        if floating(m):
            return live(m)
    scheme=m.quant_method.quant_method if dynamic else m.quant_method
    fn=method(scheme,'apply',('layer','x','bias'))
    name=type(scheme).__name__
    if dynamic:
        require(name=='AscendW8A8DynamicLinearMethod' and scheme.act_quant_type==torch.int8 and
                {'torch_npu.npu_dynamic_quant','torch_npu.npu_quant_matmul'}<=set(calls(fn)),
                'DYNAMIC_READER')
    else:
        require(name=='AscendUnquantizedLinearMethod' and
                any(c.endswith(('unquantized_gemm','linear')) for c in calls(fn)), 'BF16_READER')
    return scheme


def projection_set(runner,doc,name,identity):
    spec=CONTRACTS[name]
    plan=doc['projection']
    g=plan['geometry']
    tp=len(identity['tp'])
    items=[]
    for family,i,path in projection_paths(doc):
        if spec.mode in COMPUTE_MODES and (items or
                family['role']!=doc['layer_roles']['roles']['projection']['path']):
            continue
        if spec.mode=='weight' and dict(layer=i,role=family['role'])!=plan['weight_target']:
            continue
        module=runner.model.get_submodule(path)
        dynamic=family['format']!= 'BF16'
        shape=dimensions(g,family,tp)
        layout(module,shape,dynamic,family['format'])
        require(getattr(module,'tp_size',tp)==tp and
                getattr(module,'tp_rank',identity['tp'].index(identity['rank']))==identity['tp'].index(identity['rank']),
                'LINEAR_TP')
        match_dynamic(module,dynamic)
        if family['partition']=='q_k_v':
            parent=runner.model.get_submodule(path.rsplit('.',1)[0])
            expected_copies=max(1,tp//g['num_key_value_heads'])
            require(getattr(module,'num_kv_head_replicas',1)==expected_copies
                    and (parent.num_heads*g['head_dim'],parent.num_kv_heads*g['head_dim'])==shape[1][:2]
                    and parent.qkv_proj is module and getattr(parent,'output_gate_proj',None) is not module,
                    'QKV_GEOMETRY')
        items.append((path,module))
    if not dynamic:
        # The floating substitution is local to the declared producer. A sibling
        # that reads the same hidden states must receive the original.
        family=doc['layer_roles']['roles']['projection']['path']
        suffix=doc['paths']['suffixes'][family]
        items=[(p,m) for p,m in items if p.endswith('.'+suffix)]
    require(items and len(set(id(m) for _,m in items))==len(items),'LINEAR_ALIAS')
    return tuple(items)


@dataclass(frozen=True,eq=False)
class Target:
    items: tuple
    name: str
    tp: tuple
    member: int
    geometry: dict
    dynamic: bool
    pointers: tuple
    branch: str = ''
    reader: str = ''

    @property
    def writers(self):
        return tuple((id(m),p) for p,m in self.items)

    def owns(self,runner):
        return (all(runner.model.get_submodule(p) is m for p,m in self.items)
                and self.pointers==pointers(self.items))

    def equivalent(self,other):
        return (type(other) is Target and self.name==other.name and self.writers==other.writers
                and self.branch==other.branch and self.reader==other.reader and self.pointers==other.pointers and self.tp==other.tp and self.member==other.member)


def pointers(items):
    return tuple((id(m),id(getattr(m,'quant_method',None)),tuple((id(t),t.data_ptr(),tuple(t.shape),
                  tuple(t.stride()),str(t.dtype)) for key in ('weight','bias','weight_scale','weight_scale_fp32','weight_offset','_mxfp8_weight_buf','_mxfp8_scale_buf')
                  if isinstance((t:=getattr(m,key,None)),torch.Tensor))) for _,m in items)


def visible_activation(fn,m,down):
    edges=calls(fn)
    if 'self.act_fn' in edges:
        return True
    if 'maybe_fused_act_quant' not in edges:
        return False
    # The framework helper can bypass act_fn entirely. Only admit its
    # verified fallback when there is no fused producer for this consumer.
    import sys
    helper=fn.__globals__.get('maybe_fused_act_quant')
    mod=sys.modules.get('vllm.model_executor.layers.fusion.fused_act_quant')
    if not callable(helper) or helper is not getattr(mod,'maybe_fused_act_quant',None):
        return False
    nodes=ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fn))))
    sites=[n for n in nodes if isinstance(n,ast.Call) and ast.unparse(n.func)=='maybe_fused_act_quant']
    if len(sites)!=1 or [ast.unparse(a) for a in sites[0].args]!=['self.act_fn','x','self.down_proj']:
        return False
    key=mod.get_input_quant_key(down)
    return 'act_fn' in calls(helper) and (key is None or
                                         mod._FUSED_ACT_QUANT.get((type(m),key)) is None)


def decoder_checks(runner,items,rule,g,heads,*,role=None):
    from .decoder import unit_weight
    branch=rule['adapters'][0]
    for p,m in items:
        parent=runner.model.get_submodule(p.rsplit('.',1)[0])
        if branch in ('shared_qk_norm','sliding_rope'):
            edges=calls(method(parent,'forward',('positions','hidden_states')))
            require(edges.count('self.qk_norm')==2 and 'self.attn' in edges and
                    parent.num_heads==heads['q'] and parent.num_kv_heads==heads['kv']
                    and parent.scale_query_by==g['qk_scale_factor'] and
                    (parent.rotary_emb is not None)==bool(g['layer_rope_theta'][parent.layer_idx]),
                    'ATTENTION_READER')
            if branch=='shared_qk_norm':
                require(m is parent.qk_norm,'NORM_OWNER')
                unit_weight(m,g['head_dim'])
            else:
                require(m is parent.rotary_emb and 'self.rotary_emb' in edges,'ROPE_OWNER')
        if branch=='standard_rope':
            edges=calls(method(parent,'forward',('positions','hidden_states')))
            require({'self.attn','self.rotary_emb','self.qkv_proj'}<=set(edges) and
                    parent.rotary_emb is m and parent.num_heads==heads['q'] and
                    parent.num_kv_heads==heads['kv'] and parent.head_dim==g['head_dim'],
                    'ROPE_OWNER')
        if branch in ('weighted_rms_norm','fused_residual_norm'):
            from .rms import validate_norm
            validate_norm(runner,p,m,parent,g,branch)
        if branch in ('standard_paged_kv','standard_attention_denominator','direct_attention_denominator'):
            from .paged import validate_site
            validate_site(m,g,heads,branch,int(p.split('.')[-2]))
        if branch=='standard_residual_add':
            fn=method(parent,'forward',('hidden_states','positions'))
            source=ast.parse(textwrap.dedent(inspect.getsource(fn)))
            require('self.'+p.split('.')[-1] in calls(fn) and sum(
                    isinstance(n,ast.BinOp) and isinstance(n.op,ast.Add) and
                    {ast.unparse(n.left),ast.unparse(n.right)}=={'residual','hidden_states'} for n in ast.walk(source))==2,
                    'STANDARD_RESIDUAL')
        if branch=='dense_swiglu':
            require(parent.act_fn is m and 'SiluAndMul' in type(m).__name__ and
                    {'self.gate_up_proj','self.down_proj'}<=set(calls(type(parent).forward))
                    and visible_activation(type(parent).forward,m,parent.down_proj),
                    'DENSE_SWIGLU')
        if branch=='tp_sum':
            require(getattr(m,'reduce_results',False) is True and len(items)>0,'TP_SUM_REDUCTION')
        if branch=='bf16_gemm':
            layout(m,(heads['q']*g['head_dim'],(g['hidden_size'],)),False)
            match_dynamic(m,False)
        if role=='image_patches':
            from ..service_visual_site import declared_patch
            declared_patch(runner.model,p,m,branch,rule['reader'])
        if branch in ('independent_head','softcap','nonfinite_head','head_gemm'):
            model=runner.model
            edges=calls(method(model,'compute_logits',('hidden_states',)))
            require(m is model.lm_head and 'self.logits_processor' in edges,
                    'HEAD_READER')
            if branch=='head_gemm':
                from ..service_matmul_layout import backing
                from ..service_matmul_call import reference
                w=m.weight
                require(w.ndim==2 and w.shape[1]==g['hidden_size'] and backing(w)>0,
                        'RANGE_HEAD_GEOMETRY')
                reference(w.shape[1],1)
            if branch=='softcap':
                require(getattr(model,'output_multiplier',None)==g.get('output_multiplier')
                        and model.final_logit_softcapping==g['final_logit_softcapping']
                        and 'torch.tanh' in edges,'HEAD_SOFTCAP')
            elif branch=='nonfinite_head':
                require(not getattr(model,'final_logit_softcapping',None) and 'torch.tanh' not in edges
                        and not getattr(model.logits_processor,'soft_cap',None),'HEAD_UNDECLARED_CAP')


def floating_qsa_site(runner,identity,site,module,adapter):
    """Only lend a private input to the selected Q/G/K/V GEMM. Leave the index reader intact."""
    from ..service_admission import ownership
    from ..service_catalogue import PROJECTION
    from ..service_model_manifest import service
    from ..service_profiles import Q4
    doc=service().release.native_document
    rule=doc['layer_roles']['roles']['projection']
    name,=tuple(k for k,spec in CONTRACTS.items() if spec.role is PROJECTION and spec.mode=='previous')
    branch=check_branch(rule,'qsa_bf16' if 'qsa_bf16' in rule['adapters'] else 'separate_qkv')
    tp=tuple(identity['tp'])
    rank=identity['rank']
    owner=ownership(runner,module,Q4,rank,tp)
    g=doc['projection']['geometry']
    layout(module,(g['hidden_size'],owner['columns']),False)
    items=((site,module),)
    target=Target(items,name,tp,tp.index(rank),g,False,pointers(items),branch)
    dispatch=dict(mode='previous',reader='AscendUnquantizedLinearMethod.apply',
                  unit='private_bf16_input')
    facts=dict(site=site,method=adapter.__name__,branch=branch,ownership=owner,
               dispatch=dispatch,replica=None,witness=location_identity(
                   identity,site,adapter.__name__,owner,(dispatch,target.pointers)))
    return facts,target,adapter


def candidate(runner,identity,name):
    from .execution import LinearBinding
    release=linear_release()
    doc=release.native_document
    require(identity['model_release']==release.reference() and identity['operations'][name]['status']=='candidate',
            'UNDECLARED_CONTRACT')
    config=identity['runtime']
    from ..service_catalogue import PCP_NAME, PATCH_NAMES
    if name==PCP_NAME:
        from ..service_worker import candidate as restore
        require(config['pcp']>1 and config['eager'],'PCP_NOT_ENABLED')
        return restore(runner,identity,CONTRACTS[name].role)
    require((config['runner']=='v2' or ((name==SAMPLING_NAME or name in PATCH_NAMES) and config['runner']=='v1'))
            and config['eager'] and config['pp']==config['pcp']==config['dcp']==1
            and not any(config[k] for k in ('dbo','lora','external_kv','speculative')) and
            getattr(runner,'batch_sharder',None) is None, 'LINEAR_DEPLOYMENT')
    spec=CONTRACTS[name]
    key=spec.role.key
    rule=doc['layer_roles']['roles'][key]
    if name==SAMPLING_NAME or key in ('expert_capacity','expert_routing') or 'router_reduction' in rule['adapters']:
        from ..service_worker import candidate as sample
        return sample(runner,identity,spec.role)
    g=doc['projection']['geometry']
    native=identity.get('replica',{}).get('physical',identity)
    tp=tuple(native['tp'])
    member=tp.index(native['rank'])
    heads=kv_partition(g['num_attention_heads'],g['num_key_value_heads'],len(tp),member)
    fmt=doc['projection']['families'][0]['format']
    dynamic=key=='projection' and fmt!='BF16'
    if key=='projection':
        items=projection_set(runner,doc,name,identity)
    else:
        items=tuple((p,runner.model.get_submodule(p)) for p in identity['roles'][key]['paths'])
        if key=='matmul_inputs':
            items=items[-1:]
        from ..service_catalogue import TILING_NAMES
        if name in TILING_NAMES:
            from .a5_paged import selected
            items=tuple((p,m) for p,m in items if m.attn.impl.sliding_window is None and
                        not selected(m.attn.impl))
            require(items,'TILING_STANDARD_FIA_REQUIRED')
        require(items,'NO_LAYER')
        decoder_checks(runner,items,rule,g,heads,role=key)
    branch=rule['adapters'][0]
    if key=='projection' and dynamic:
        branch=next(group['adapter'] for group in doc['projection']['binding_groups']
                    if (doc['projection']['weight_target']['role'] if spec.mode=='weight' else rule['path'])
                    in group['roles'])
    if key=='projection' and fmt in FLOAT_FORMATS:
        branch=FLOAT_FORMATS[fmt]
    check_branch(rule,branch)
    target=Target(items,name,tp,member,g,dynamic,pointers(items),branch,rule['reader'])
    paths=[p for p,m in items]
    facts=dict(role=key,method=LinearBinding.__name__,branch=branch,layout='declared',paths=paths,
               site=paths[0],ownership=dict(member=member,heads=heads),dispatch=dict(reader=rule['reader'],
               mode=spec.mode,branches=rule['adapters']),replica=dict(count=len(paths)))
    if key=='projection' and dynamic:
        readers={p:next(group['adapter'] for group in doc['projection']['binding_groups']
                        if family['role'] in group['roles']) for family,_,p in projection_paths(doc)}
        facts['dispatch'].update(reader_kind='independent_linear',
                                 readers=[dict(path=p,adapter=readers[p]) for p in paths])
    if spec.mode in ('weight','weight_scale'):
        from ..service_projection_snapshots import snapshot_fields
        regions=operand_regions(items,spec.mode)
        if fmt in FLOAT_FORMATS:
            facts['dispatch'].update(float_format=fmt,operand_fields=[r.label for r in regions])
        _,_,fields,_=snapshot_fields(facts['dispatch'],spec.mode)
        require(fields=={r.label for r in regions},'LINEAR_SNAPSHOT_FIELDS')
        facts['budget']=policy_for(spec.mode,regions)
    if key=='vocabulary':
        from ..service_vocabulary_site import tokens_for,check_unique
        head=items[0][1]
        ids=tokens_for(head,runner)
        check_unique(runner.model,head,ids,audit=facts['dispatch'])
        facts['dispatch']['tokens']=list(ids)
        facts['budget']=dict(snapshot_bytes=0,block_bytes=65536,within_scope=True,recovery='NATIVE_RELOAD')
    if key in ('projection_output','vocabulary','head_reduction') or branch=='head_gemm':
        from ..service_reduction_site import local_partition
        facts['ownership']['partition']=local_partition(items[0][1],tp,member)
    facts['witness']=location_identity(identity,paths[0],branch,facts,target.pointers)
    return facts,target,LinearBinding


def resolve_sites(runner,names,identity,boots):
    sites={}
    for name in names:
        row=sites[name]={}
        try:
            facts,target,_=candidate(runner,identity,name)
            row.update(facts)
            if len(names)==1 and CONTRACTS[name].persistent:
                from .restart import before_fields
                row['streamed_before']=before_fields(target,CONTRACTS[name],row)
            row['permit']=permit(name,row['witness'],identity['rank'],identity['replica']['world'],boots)
        except Exception as exc:
            row['reason']=type(exc).__name__+' '+str(exc)[:220]
    return sites


def verify_group(name,sites,identities):
    require(len(sites)==len(identities)>0 and all(s['layout']=='declared' and s['paths']==sites[0]['paths']
            and s['role']==CONTRACTS[name].role.key and s['ownership']['member']==i['tp'].index(i['rank'])
            and i['operations'][name]['status']=='candidate' for s,i in zip(sites,identities,strict=True)), 'LINEAR_GROUP')
    for tp in {tuple(i['tp']) for i in identities}:
        members=[s for i,s in zip(identities,sites) if tuple(i['tp'])==tp]
        require(sorted(s['ownership']['member'] for s in members)==list(range(len(tp))), 'LINEAR_TP_GROUP')
        by_member=sorted(members,key=lambda s:s['ownership']['member'])
        if CONTRACTS[name].role.key=='vocabulary':
            require(all(s['dispatch']['tokens']==sites[0]['dispatch']['tokens'] for s in members),
                    'VOCAB_TOKEN_MISMATCH')
        for index,site in enumerate(by_member):
            part=site['ownership']['heads']
            copies=[i for i,peer in enumerate(by_member) if peer['ownership']['heads']['heads']==part['heads']]
            require(index in copies and copies==part['replicas'],'LINEAR_KV_REPLICATION')
