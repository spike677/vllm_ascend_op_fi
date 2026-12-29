"""Developer-only CPU replay of the reviewed V4.1 image W8 loading/reader methods.

The verification process executes only named function definitions of
pinned upstream files. It does not import or patch vLLM, load a model, or
package framework code. ND tensors stand in for NPU format conversion.
"""
import __future__
import ast
import hashlib
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_expert_w8 import describe, scope, targets
from fault_injection.b3.service_projection_binding import tensors, slot_layout
from fault_injection.b3.service_snapshot_budget import BUDGET, OBJECT

SOURCE='8314754de99ed2ad1be71e75a2ae25eade6db43ea1542b32c0ea76d207b27e9f'
GAIN=CONTRACTS['b3.row21.weight_scale_corruption'].gain


def original(source):
    if hashlib.sha256(source).hexdigest()!=SOURCE:
        raise ValueError('UNREVIEWED_W8_SOURCE')
    tree=ast.parse(source)
    cls,=[x for x in tree.body if isinstance(x,ast.ClassDef) and
           x.name=='AscendW8A8DynamicFusedMoEMethod']
    definitions=[]
    for parent,name in ((tree,'scale_from_float_to_int64'),(cls,'process_weights_after_loading'),
                        (cls,'_get_mlp_weights'),(cls,'get_fused_mc2_weights')):
        method,=[m for m in parent.body if isinstance(m,ast.FunctionDef) and m.name==name]
        definitions.append(method)
    return compile(ast.Module(body=definitions,type_ignores=[]),'w8a8_dynamic.py','exec',
                   flags=__future__.annotations.compiler_flag)


def estimate(groups, layout, fields, layers):
    # Raw bytes only. Stacked copies and cloned lists have different object sizes.
    sizes={'weight':[],'weight_scale':[]}
    for g in groups:
        n,c,h=layout[g.projection+'_weight']['shape']
        for k in g.weight+g.scales():
            mode='weight' if k in g.weight else 'weight_scale'
            slots=1 if '_list.' in k else n
            per=slots*c*(h if mode=='weight' else 1)*fields[k].element_size()
            if '_list.' not in k:
                sizes[mode].append(per)
            elif k.endswith('_list.0'):
                sizes[mode].extend([per]*n)
    result={}
    for mode,spans in sizes.items():
        result[mode]=dict(per_layer_bytes=sum(spans),largest_bytes=max(spans),
                          exceeds_single_object=max(spans)>OBJECT[mode],
                          per_rank_bytes=sum(spans)*layers,rank_cap_bytes=BUDGET[mode],
                          exceeds_rank=sum(spans)*layers>BUDGET[mode])
    return result


def case(load, layout, layers, listed, fused, mega, special=False):
    seen=[]
    def nz(tensor,fmt):
        assert fmt==29
        seen.append(list(tensor.shape))
        return tensor
    api=dict(torch=torch,torch_npu=NS(npu_format_cast=nz),ACL_FORMAT_FRACTAL_NZ=29,
             get_ascend_config=lambda:NS(enable_fused_mc2=int(fused)),
             QuantType=NS(W8A8='W8A8'),get_current_vllm_config=lambda:None,
             use_cann_megamoe=lambda _:mega,MoEWeights=NS,MoECommType=NS(FUSED_MC2=3),
             _EXTRA_CTX=NS(moe_comm_type=3 if fused else 0,use_mega_moe=mega))
    exec(load,api)
    engine=NS(quant_type='W8A8',use_expert_weight_list=listed)
    obj=NS(activation='swigluoai_uninterleave' if special else 'silu')
    for name,c,h in [('w13',6,8),('w2',8,3)]:
        setattr(obj,name+'_weight',torch.arange(2*c*h,dtype=torch.int8).reshape(2,c,h))
        x=torch.arange(1,2*c+1,dtype=torch.bfloat16).reshape(2,c,1)
        setattr(obj,name+'_weight_scale',x)
        setattr(obj,name+'_weight_offset',torch.zeros_like(x))
    with patch.object(torch,'npu',NS(empty_cache=lambda:None),create=True):
        api['process_weights_after_loading'](engine,obj)
    assert seen==[[2,8,6],[2,3,8]]
    fields=dict(tensors(obj,True))
    pin=NS(role='experts',pointers=[(k,x,slot_layout(k,x)) for k,x in fields.items()])
    groups=describe(pin)
    key=('experts',0)
    report=scope(NS(logical=[key],pins={key:pin},aliases={key:{key}}))
    assert not report['issues'] and not report['executable']
    for mode,pattern in (('weight','_weight'),('weight_scale','_scale')):
        physical={x.untyped_storage().data_ptr():x.untyped_storage().nbytes()
                  for k,x in fields.items() if pattern in k and 'offset' not in k and
                  ('scale' not in k if mode=='weight' else 'bias' not in k)}
        assert sum(physical.values())==report[mode]['bytes']
    if fused:
        args=api['get_fused_mc2_weights'](engine,obj)
        pairs=((args.w1,args.w1_scale),(args.w2,args.w2_scale))
    else:
        w1,s1,w2,s2=api['_get_mlp_weights'](engine,obj)
        pairs=((w1,s1),(w2,s2))
    actual=fused and (not special or mega)
    checks=[]
    for g,(weights,scales) in zip(groups,pairs,strict=True):
        g.check_arguments(fields,weights,scales,fused=actual,mega=mega)
        changed=targets(g,fields,gain=GAIN)
        expected=torch.tensor([3,6,9,12] if g.projection=='w13' else [8,16],
                              dtype=torch.float32).repeat_interleave(3 if g.projection=='w13' else 8)*GAIN
        for keys in (g.base,g.mirror,g.fused):
            if keys:
                result=torch.cat([changed[k].flatten() for k in keys])
                reference=expected.view(torch.int32).long() if keys==g.fused else expected.to(result.dtype)
                assert torch.equal(result,reference)
        checks.append(dict(role=g.projection,reader=g.readers(fused=actual,mega=mega),
                           edited=list(changed),aliases=list(g.aliases)))
    return dict(listed=listed,enable_fused_mc2=fused,mega=mega,activation=obj.activation,
                tiny=report,payloads=checks,estimate=estimate(groups,layout,fields,layers))


def check(source,layout,layers):
    if not __debug__:
        raise RuntimeError('REPLAY_REQUIRES_ASSERTIONS')
    load=original(source)
    return [case(load,layout,layers,listed,*branch)
            for listed in (False,True)
            for branch in ((False,False),(True,False),(True,True),
                           (True,False,True),(True,True,True))]


def shared_dispatch_034(folder, expected):
    """Replay the reference 0.34 receiver selection with CPU argument spies.

    The pin is for repeatable offline source replay only. No runtime admission,
    hardware result or attestation of the customer's modified build follows.
    """
    from types import MethodType
    from typing import cast

    if not __debug__:
        raise RuntimeError('REPLAY_REQUIRES_ASSERTIONS')
    mode=NS(moe_comm_type=object(),use_mega_moe=False,is_decode_only_node=False)
    config=NS(enable_super_kernel=False)
    tail=[]
    def plain(**kw):
        calls.append(('dispatch_ffn_combine',kw))
    def mega(x,ids,probs,w1,w2,buffer,**kw):
        calls.append(('mega_moe',dict(kw,probs=probs,weight1=w1,weight2=w2)))
        return x,torch.tensor([1])
    def foreach(x,y):
        tail.append('foreach')
        return torch._foreach_add(x,y)
    class Dispatcher:
        ep_world_size=16
        moe_all_to_all_group_name='ep'
        global_bs=0
        max_num_tokens_per_rank=8
    api=dict(torch=NS(ops=NS(_C_ascend=NS(dispatch_ffn_combine=plain)),nn=torch.nn,
                      float32=torch.float32,int32=torch.int32,int8=torch.int8,
                      empty_like=torch.empty_like,_foreach_add=foreach),
             MoECommType=NS(FUSED_MC2=mode.moe_comm_type),_EXTRA_CTX=mode,
             get_ascend_config=lambda:NS(ascend_compilation_config=config),
             TokenDispatcherWithMC2=Dispatcher, FusedExpertsResult=NS,cast=cast,
             moe_utils=NS(_get_cann_mega_moe_quant_settings=lambda _: (1,2,3)),
             get_current_hardware_profile=lambda:NS(supports=lambda cap:False),
             HardwareCapability=NS(CANN_MEGAMOE_MXFP=object()),logger=NS(warning_once=lambda *a:None))
    sources={}
    for file,names in (
            ('fused_moe',('_plain_tail_add_enabled','_combine_shared_and_routed_output',
                          '_megamoe_shared_expert_fused')),
            ('moe_comm_method',('_apply_cann_mega_moe','fused_experts'))):
        rel='vllm_ascend/ops/fused_moe/'+file+'.py'
        data=(folder/rel).read_bytes()
        sources[rel]=hashlib.sha256(data).hexdigest()
        if sources[rel]!=expected[rel]:
            raise ValueError('W8_REPLAY_SOURCE')
        tree=ast.parse(data)
        methods=[]
        for name in names:
            node,=[m for m in ast.walk(tree) if isinstance(m,ast.FunctionDef) and m.name==name
                   and (name!='fused_experts' or any(isinstance(a,ast.Attribute)
                        and a.attr=='_apply_cann_mega_moe' for a in ast.walk(m)))]
            node.decorator_list=[]
            methods.append(node)
        exec(compile(ast.Module(body=methods,type_ignores=[]),rel,'exec',
                     flags=__future__.annotations.compiler_flag),api)
    args=('shared_l1_weights','shared_l2_weights','shared_l1_weights_sf','shared_l2_weights_sf')
    shared=NS(megamoe_shared_weights_ready=True,_megamoe_shared_fusion_disabled=False)
    layer=NS(ascend_megamoe_fold_scale=2.,routed_scaling_factor=3.)
    group=NS(ascend_shared_experts=shared,token_dispatcher=Dispatcher(),mega_moe_symm_buffer=NS(),
             enable_fused_mc2=1,expert_token_nums=torch.zeros(1),swiglu_limit=1.,mega_moe=mega)
    group._apply_cann_mega_moe=MethodType(api['_apply_cann_mega_moe'],group)
    mask=torch.tensor([True,False])
    probs=torch.tensor([[.75,.25],[0.,0.]])
    weights=NS(w1=[object()],w2=[object()],w1_scale=[object()],w2_scale=[object()],
               w1_scale_bias=[],w2_scale_bias=[])
    packet=NS(layer=layer,hidden_states=torch.zeros(2,4),topk_ids=torch.tensor([[1,2],[0,0]]),
              weights=weights,quant=NS(quant_type='W8A8'),routing=NS(mc2_mask=mask),topk_weights=probs)
    results=[]
    for enabled,ready,disabled,abi in (
            (False,False,False,args),(True,False,False,args),(True,True,False,args),
            (True,True,True,args),(True,True,False,args[:-1])):
        mode.use_mega_moe=enabled
        shared.megamoe_shared_weights_ready=ready
        shared._megamoe_shared_fusion_disabled=disabled
        group._mega_moe_supported_kwargs=abi
        fused=api['_megamoe_shared_expert_fused'](group)
        assert fused==(enabled and ready and not disabled)
        fields=[object() if fused else None for k in args]
        weights.shared_w1,weights.shared_w2,weights.shared_w1_scale,weights.shared_w2_scale=fields
        calls=[]
        api['fused_experts'](group,packet)
        (provider,kw),=calls
        assert provider==('mega_moe' if enabled else 'dispatch_ffn_combine')
        assert kw['weight1'] is weights.w1 and kw['weight2'] is weights.w2
        assert torch.equal(kw['probs'],probs*(2 if fused else 1))
        assert torch.equal(kw['x_active_mask'].bool(),mask)
        assert kw['l1_weights_sf' if enabled else 'scale1'] is weights.w1_scale
        assert kw['l2_weights_sf' if enabled else 'scale2'] is weights.w2_scale
        seen=[k for k,v in zip(args,fields,strict=True) if k in kw and kw[k] is v]
        assert seen==(list(abi) if fused else [])
        results.append(dict(provider=provider,shared_ready=ready,disabled=disabled,
                            folded_scale=2 if fused else 1,shared_inputs=seen,
                            complete_arguments=not fused or len(seen)==len(args)))
    for flag in (False,True):
        config.enable_super_kernel=flag
        group._plain_tail_add=api['_plain_tail_add_enabled']()
        assert group._plain_tail_add!=flag
        if group._plain_tail_add:
            tail.append('plain')
        value=api['_combine_shared_and_routed_output'](group,torch.tensor(2.),torch.tensor(3.))
        assert value.item()==5
    assert tail==['plain','foreach'] and not results[-1]['complete_arguments']
    return dict(source=sources,receivers=results,tail=tail,installed_on_site=False,
                actual_hardware_call=False,qualification_granted=False)
