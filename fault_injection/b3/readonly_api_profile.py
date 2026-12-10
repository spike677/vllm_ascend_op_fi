"""Reviewed observation points, not mutation targets or compatibility verdicts."""
import sys
import inspect
from .model_profile import stored

# Look up already-loaded objects only. No custom-op re-registration/imports.
NAMESPACES = {
    'torch_npu': ('npu_dynamic_quant','npu_quant_matmul','npu_grouped_matmul','npu_add_rms_norm'),
    'vllm_ascend.models.qwen4_exp.qsa': (
        'prepare_qsa_dynamic_quant','qsa_dynamic_quant_prefix','can_fuse_qsa_separate_projection_prepare',
        '_qsa_shared_dynamic_quant_with_output'),
    'vllm_ascend.models.qwen4_exp.qsa_projection_quant': (
        'prepare_qsa_dynamic_quant','qsa_dynamic_quant_prefix','can_fuse_qsa_separate_projection_prepare'),
    'vllm.model_executor.layers.fused_moe.runner.moe_runner': ('_moe_forward_shared',),
    'vllm_ascend.ops.fused_moe.fused_moe': ('_moe_forward_shared',),
}


def callable_attribute(obj, attr):
    value=inspect.getattr_static(obj,attr,None)
    if isinstance(value,(staticmethod,classmethod)):value=value.__func__
    return callable(value) and not isinstance(value,property)


def targets(model):
    """Branch facts come from actual _run_qsa kwargs and called prepare/apply.

Registered opaque functions can retain old function references. Wrapping them
does not claim coverage; inner instance methods and API attributes are observed
separately, including direct quant_method.apply calls that skip module hooks.
"""
    result=[];missing=[];seen=set()
    def add(obj,attr,site):
        if obj is None:
            missing.append(dict(site=site,status='UNRESOLVED',reason='NAMESPACE_NOT_LOADED'))
        elif (id(obj),attr) not in seen:
            result.append((obj,attr,site));seen.add((id(obj),attr))
    for namespace,attributes in NAMESPACES.items():
        for attr in attributes:add(sys.modules.get(namespace),attr,namespace+'.'+attr)
    for path,module in model.named_modules():
        for attr in ('_run_qsa','_project_qkv_gate','project_qk','_forward_impl'):
            if callable_attribute(module,attr):add(module,attr,path+'.'+attr)
        method=stored(module,'quant_method')
        for level,obj in (('quant_method',method),('quant_method.quant_method',stored(method,'quant_method'))):
            if obj is not None:
                for attr in ('apply','prepare_input_for_overlap'):
                    if callable_attribute(obj,attr):add(obj,attr,path+'.'+level+'.'+attr)
    if len(result)>2048:raise ValueError('READONLY_API_TARGET_BUDGET_EXCEEDED')
    return result,missing
