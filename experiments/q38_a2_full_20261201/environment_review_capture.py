"""A2-only read-only review capture from a SHA-pinned reference inventory.

This builds a portable technical template from the *reviewed* 0.26 runtime,
not an allowlist from an arbitrary Yellow deployment. No model calls, hooks,
permits, native loading or tensor values are touched.
"""
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path

from demoncat.runtime.vllm_ascend.worker_extension.environment_admission import observe_callable,validate_review

VISUAL_NAMES=frozenset(('external.conv3d_compute_downcast','17.spatial_padding',
    'external.conv3d_output_gain','20.operator_input_precision_transform',
    '32.conv3d_input_e4m3range_fakequant','external.conv3d_internal_recompute',
    '20.operator_input_precision_transform.bits4','20.operator_input_precision_transform.bits2',
    '20.operator_input_precision_transform.to_fp16'))


def recipes(record):
    name=record['l3']['mechanism'];targets=record['l3']['resolved_targets']
    if name in ('external.row38_entry_int8','external.row38_hccl_int8'):
        return [dict(root='python_module',module_path='vllm.distributed.communication_op',
                     attribute='tensor_model_parallel_all_reduce')]
    if name=='external.row24_exponential_noise':
        return [dict(root='runner',module_path='',attribute='sampler.forward')]
    result=[]
    for path in targets:
        if name=='17.spatial_padding' and path=='patch_embed.proj':path='visual.'+path
        if path.endswith(('.weight','.weight_scale')):path=path.rsplit('.',1)[0]
        # These mechanisms intentionally wrap Attention.forward. Check the
        # stable parent call boundary rather than rejecting our own active hook.
        # Existing provider source, actual writer/consumer and ownership guards
        # still validate the wrapped inner implementation on every use.
        if name in ('15.alias_detach','28.fia.query_partition_proxy') and path.endswith('.attn'):
            path=path.removesuffix('.attn')
        attribute='impl.forward' if name.startswith(('external.row14_','external.row40_')) else 'forward'
        # Norm18Site creates these event labels for the two results of
        # vllm::triton_split_qkv_rmsnorm_mrope; they are NOT model attributes.
        # Pin the actual parent forward, matching Norm18Site.install's source
        # check. The provider retains its exact dispatch/output/consumer guards.
        if name.startswith('18.') and path.endswith(('.self_attn.fused.q_norm','.self_attn.fused.k_norm')):
            result.append(dict(root='model',module_path=path.rsplit('.fused.',1)[0],attribute='forward'))
            continue
        result.append(dict(root='model',module_path=path,attribute=attribute))
        if name.startswith('18.'):
            result.append(dict(root='model',module_path=path,attribute='forward_oot'))
    unique={json.dumps(row,sort_keys=True):row for row in result}
    return list(unique.values())


def source_key(observed):
    return observed['module'].replace('.','/')+'.py'


def capture(worker, reference, inventory, *, review_sha256):
    from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for
    from demoncat.runtime.vllm_ascend.worker_extension.qwen38.bootstrap import idle
    authority=authority_for(worker)
    if authority is None or authority.source!='BLUE_COMBINATION':
        raise PermissionError('REVIEW_CAPTURE_BLUE_TRUSTED_INSTANCE_REQUIRED')
    idle(worker)
    known={package+'/'+name:sha for package,files in inventory['files'].items() for name,sha in files.items()}
    reviews={};diagnostics=[];errors=[]
    for record in reference['records']:
        name=record['l3']['mechanism'];targets=[]
        for item in recipes(record):
            origin='LIVE_INSTANCE'
            try:observed=observe_callable(worker,item)
            except ValueError as error:
                if (str(error)!='TARGET_MODULE_MISSING' or name not in VISUAL_NAMES
                        or item!=dict(root='model',module_path='visual.patch_embed.proj',attribute='forward')):
                    errors.append(dict(mechanism=name,target=item,code=str(error)))
                    continue
                # The text-only profile may not construct its vision encoder.
                # Pin the exact reviewed Conv3d class method as an expectation,
                # never describe it as a live visual observation. Actual visual
                # capabilities still resolve the real module and compare it.
                import torch.nn.modules.conv
                observed=observe_callable(worker,dict(root='python_module',module_path='torch.nn.modules.conv',attribute='Conv3d.forward'))
                origin='FROZEN_CONV3D_SOURCE_CLASS; NOT_LIVE_VISUAL_EVIDENCE'
            key=source_key(observed)
            if known.get(key)!=observed['source_sha256']:
                errors.append(dict(mechanism=name,target=item,code='REVIEW_CAPTURE_SOURCE_NOT_PREVIOUSLY_PINNED:'+key,observed=observed))
                continue
            targets.append(dict(item,expected=observed))
            diagnostics.append(dict(mechanism=name,target=item,expectation_source=origin))
        roles={'41.tail_column':['postwrite'],'26.fia_destination':['postwrite'],
               '20.buffer_substitute':['postwrite'],'external.row38_hccl_int8':['hccl_quant']}.get(name,[])
        env=record['environment']
        reviews[name]=dict(reviewed=True,review_sha256=review_sha256,targets=targets,
            constraints={'tp':2,'eager':True},native_roles=roles,
            native_abi={role:{k:env[k] for k in ('cann','torch','torch_npu')} for role in roles})
    if not errors:validate_review(reviews,{r['l3']['mechanism'] for r in reference['records']})
    return dict(rank=worker.rank,technical_review=reviews,diagnostics=diagnostics,
                errors=errors,model_class=type(worker.model_runner.model).__module__+'.'+type(worker.model_runner.model).__qualname__,
                observed_module_paths=[n for n,_ in worker.model_runner.model.named_modules()] if errors else [],
                evidence_kind='READ_ONLY_MATCH_TO_REVIEWED_REFERENCE_SOURCE',qualification_granted=False)


def compile_document(reference, captures, *, runtime_sha256, implementation_sha256, transition):
    if any(row.get('errors') for row in captures):raise ValueError('TECHNICAL_CAPTURE_ERRORS_CANNOT_REGISTER')
    if (type(captures) is not list or sorted(r.get('rank') for r in captures)!=[0,1]
            or captures[0]['technical_review']!=captures[1]['technical_review']):
        raise ValueError('TECHNICAL_CAPTURE_TWO_RANK_IDENTICAL_REQUIRED')
    result=deepcopy(reference)
    result.update(schema='dcat.product.formal_l3.v2',technical_review=deepcopy(captures[0]['technical_review']),
                  runtime_sha256=runtime_sha256,implementation_sha256=implementation_sha256,transition=deepcopy(transition))
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
    validate(result)
    return result
