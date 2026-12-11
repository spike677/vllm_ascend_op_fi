"""Actual FIA local-head and residual geometry; no model-width defaults."""
import torch


def dimensions(source_columns,residual_columns):
    if (type(source_columns) is not int or type(residual_columns) is not int
            or not 0<source_columns<=residual_columns):
        raise ValueError('B3_ROW26_PREFIX_WIDTH_UNSUPPORTED')
    return dict(source_columns=source_columns,residual_columns=residual_columns)


def bound(attention,norm):
    impl=getattr(attention,'impl',None);heads=getattr(impl,'num_heads',None);head=getattr(impl,'head_size',None)
    weight=getattr(norm,'weight',None)
    if (type(heads) is not int or type(head) is not int or heads<1 or head<1
            or not isinstance(weight,torch.Tensor) or weight.ndim!=1 or weight.dtype!=torch.bfloat16):
        raise ValueError('B3_ROW26_ACTUAL_GEOMETRY_UNPROVEN')
    return dimensions(heads*head,weight.numel())


def live(runtime,site):
    suffix='.self_attn.attn'
    if not isinstance(site,str) or not site.endswith(suffix):raise ValueError('B3_ROW26_DECODER_SITE_REQUIRED')
    modules=getattr(runtime,'modules',{})
    attention=modules.get(site);norm=modules.get(site[:-len(suffix)]+'.post_attention_layernorm')
    result=bound(attention,norm)
    parent=modules.get(site.rsplit('.',1)[0])
    heads=getattr(parent,'num_heads',None);head=getattr(parent,'head_dim',None)
    if type(heads) is not int or type(head) is not int or heads*head!=result['source_columns']:
        raise ValueError('B3_ROW26_PARENT_BACKEND_GEOMETRY_MISMATCH')
    return result
