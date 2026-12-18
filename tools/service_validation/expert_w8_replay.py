"""Developer-only CPU replay of the reviewed V4.1 image W8 loading/reader methods.

The verification process executes only the four named function definitions of
a pinned upstream file. It does not import or patch vLLM, load a model, or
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
