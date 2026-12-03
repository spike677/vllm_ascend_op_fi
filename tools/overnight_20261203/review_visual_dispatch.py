"""Development-only review of Qwen visual dispatch observations.

This does not generate an admission template, install hooks, or grant a profile.
Pins come from the independently reviewed 0.26 source and live inventory.
"""
import argparse
import hashlib
import json
from pathlib import Path

CLASS = 'vllm_ascend.ops.conv.AscendConv3dLayer'
MRO = [CLASS, 'vllm.model_executor.layers.conv.Conv3dLayer',
       'vllm.model_executor.layers.conv.ConvLayerBase',
       'vllm.model_executor.custom_op.CustomOp', 'torch.nn.modules.module.Module',
       'builtins.object']
PINS = {
    'forward': ('vllm.model_executor.custom_op', 'CustomOp.forward',
        '4b4ba01623005d6a93698eaec007a934dd512bf9ec7241090927de819621de2e'),
    'forward_oot': ('vllm_ascend.ops.conv', 'AscendConv3dLayer.forward_oot',
        'a68d3a61e13880cb94988c29cf2702b19dc08c09f3fa89aeb1c82da7f0af9365'),
    '_forward_conv': ('vllm.model_executor.layers.conv', 'Conv3dLayer._forward_conv',
        'd6264c05c69aeffb2451d39f5f1b09924dde1b006cf4674f0e7060e35c9ad971'),
}


def review_dispatch(dispatch):
    reasons = []
    if dispatch.get('class_name') != CLASS or dispatch.get('mro') != MRO:
        reasons.append('VISUAL_CLASS_OR_MRO_UNREVIEWED')
    if dispatch.get('methods_executed') is not False:
        reasons.append('READONLY_CONTRACT_UNPROVEN')
    methods = dispatch.get('methods', {})
    for name, (module, qualname, digest) in PINS.items():
        row = methods.get(name, {})
        if (row.get('module'), row.get('qualname'), row.get('sha256')) != (module, qualname, digest):
            reasons.append('VISUAL_SOURCE_UNREVIEWED:' + name)
        if row.get('type') != 'builtins.function' or row.get('stored_on_instance') is not False:
            reasons.append('VISUAL_CLASS_METHOD_REPLACED:' + name)
        if row.get('wrapped_attribute_present') is not False:
            reasons.append('VISUAL_WRAPPER_UNREVIEWED:' + name)
        if row.get('class_function_matches', {}).get(name) is not True:
            reasons.append('VISUAL_CLASS_FUNCTION_IDENTITY_UNPROVEN:' + name)
    selected = methods.get('_forward_method', {})
    module, qualname, digest = PINS['forward_oot']
    if (selected.get('module'), selected.get('qualname'), selected.get('sha256')) != (module, qualname, digest):
        reasons.append('VISUAL_DISPATCH_SOURCE_UNREVIEWED')
    if selected.get('type') != 'builtins.method' or selected.get('stored_on_instance') is not True:
        reasons.append('VISUAL_DISPATCH_NOT_STORED_BOUND_METHOD')
    if selected.get('bound_to_this_object') is not True:
        reasons.append('VISUAL_DISPATCH_FOREIGN_OR_UNPROVEN_SELF')
    if selected.get('class_function_matches', {}).get('forward_oot') is not True:
        reasons.append('VISUAL_DISPATCH_CLASS_FUNCTION_UNPROVEN')
    if selected.get('wrapped_attribute_present') is not False:
        reasons.append('VISUAL_DISPATCH_WRAPPER_UNREVIEWED')
    return dict(status='DISPATCH_IDENTITY_REVIEWED' if not reasons else 'NEEDS_ADAPTATION',
                reasons=sorted(set(reasons)), qualification_granted=False,
                forward_execution_proven=False, product_admission_changed=False)


def review_survey(document):
    rows = document
    if len(rows) != 2 or sorted(row['rank'] for row in rows) != [0, 1]:
        raise ValueError('EXACT_TP2_RANKS_REQUIRED')
    results = []
    for row in sorted(rows, key=lambda x: x['rank']):
        if any(row.get(key) is not False for key in
               ('authority_installed', 'permits_installed', 'injection_performed', 'model_tensors_read')):
            raise ValueError('READONLY_CONTRACT_UNPROVEN')
        targets = [m for m in row['inventory']['modules'] if m['path'] == 'visual.patch_embed.proj']
        if len(targets) != 1:
            raise ValueError('EXACT_VISUAL_TARGET_REQUIRED')
        dispatch = targets[0].get('dispatch', {})
        results.append(dict(rank=row['rank'], dispatch=dispatch, **review_dispatch(dispatch)))
    passed = all(row['status'] == 'DISPATCH_IDENTITY_REVIEWED' for row in results)
    return dict(status='DISPATCH_IDENTITY_REVIEWED' if passed else 'NEEDS_ADAPTATION',
                ranks=results, qualification_granted=False, product_admission_changed=False,
                note='Metadata and source identity only; actual visual execution and recovery remain untested.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.survey.read_bytes()
    result = review_survey(json.loads(raw))
    result['survey_sha256'] = hashlib.sha256(raw).hexdigest()
    result['reviewer_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(dict(status=result['status'], qualification_granted=False)))
