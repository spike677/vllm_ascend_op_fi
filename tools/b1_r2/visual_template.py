"""Read-only capture of B.1-r2 visual identity; no runtime or registry installation."""
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import types

VISUAL_NAMES = frozenset((
    'external.conv3d_compute_downcast', '17.spatial_padding',
    'external.conv3d_output_gain', '20.operator_input_precision_transform',
    '32.conv3d_input_e4m3range_fakequant', 'external.conv3d_internal_recompute',
    '20.operator_input_precision_transform.bits4', '20.operator_input_precision_transform.bits2',
    '20.operator_input_precision_transform.to_fp16'))
TARGET = 'visual.patch_embed.proj'

def binding_proof(target):
    value = vars(target).get('_forward_method')
    expected = inspect.getattr_static(type(target), 'forward_oot', None)
    if (type(value) is not types.MethodType or value.__self__ is not target
            or type(expected) is not types.FunctionType or value.__func__ is not expected
            or hasattr(value.__func__, '__wrapped__')):
        raise ValueError('VISUAL_FORWARD_OOT_FUNCTION_OBJECT_REQUIRED')
    return dict(bound_to_this_object=True, class_forward_oot_same_function=True,
                class_name=type(target).__module__+'.'+type(target).__qualname__,
                function_module=expected.__module__, function_qualname=expected.__qualname__,
                wrapped=False)

def capture(worker, reference, inventory):
    from demoncat.runtime.vllm_ascend.worker_extension.environment_admission import observe_callable
    modules = dict(worker.model_runner.model.named_modules())
    target = modules.get(TARGET)
    if target is None:
        raise ValueError('LIVE_VISUAL_TOWER_REQUIRED_NO_TEXT_FALLBACK')
    proof = binding_proof(target)
    known = {package+'/'+path:sha for package, files in inventory['files'].items() for path,sha in files.items()}
    observed=[]
    for attribute in ('forward', 'forward_oot', '_forward_conv'):
        item=dict(root='model', module_path=TARGET, attribute=attribute)
        actual=observe_callable(worker,item)
        key=actual['module'].replace('.','/')+'.py'
        if known.get(key)!=actual['source_sha256']:
            raise ValueError('VISUAL_SOURCE_NOT_PREVIOUSLY_REVIEWED:'+key)
        observed.append(dict(item,expected=actual))
    if not VISUAL_NAMES.issubset(reference['technical_review']):
        raise ValueError('VISUAL_NINE_REFERENCE_REQUIRED')
    return dict(rank=worker.rank, status='LIVE_VISUAL_IDENTITY_CAPTURED', binding=proof,
                targets=observed, mechanisms=sorted(VISUAL_NAMES),
                evidence_kind='LIVE_VISUAL_PROFILE_READONLY_NO_INJECTION')

def replace_visual(reference, captures, capture_sha256):
    if (type(captures) is not list or len(captures)!=2
            or sorted(r.get('rank',-1) for r in captures)!=[0,1]):
        raise ValueError('VISUAL_TWO_RANKS_REQUIRED')
    comparable=[{k:v for k,v in r.items() if k!='rank'} for r in captures]
    if comparable[0]!=comparable[1] or comparable[0].get('status')!='LIVE_VISUAL_IDENTITY_CAPTURED':
        raise ValueError('VISUAL_RANK_IDENTITY_MISMATCH')
    binding=comparable[0].get('binding',{})
    if not (binding.get('bound_to_this_object') is True and binding.get('class_forward_oot_same_function') is True
            and binding.get('wrapped') is False and set(comparable[0].get('mechanisms',[]))==VISUAL_NAMES):
        raise ValueError('VISUAL_BINDING_PROOF_REQUIRED')
    if len(capture_sha256)!=64 or any(c not in '0123456789abcdef' for c in capture_sha256):
        raise ValueError('VISUAL_CAPTURE_SHA_REQUIRED')
    result=deepcopy(reference)
    for name in VISUAL_NAMES:
        spec=result['technical_review'][name]
        spec['targets']=deepcopy(captures[0]['targets'])
        spec['review_sha256']=capture_sha256
    for key in reference:
        if key!='technical_review' and result[key]!=reference[key]:raise AssertionError('NONVISUAL_IDENTITY_CHANGED')
    for name in set(reference['technical_review'])-VISUAL_NAMES:
        if result['technical_review'][name]!=reference['technical_review'][name]:raise AssertionError('NONVISUAL_TEMPLATE_CHANGED')
    return result

class VisualCaptureExtension:
    def b1_r2_capture_visual(self):
        try:
            reference=json.loads(Path('/release/registration/formal-registry.json').read_bytes())
            inventory=json.loads(Path('/night/framework-source-inventory.json').read_bytes())
            return capture(self,reference,inventory)
        except Exception as error:
            return dict(rank=self.rank,status='REFUSED',error_type=type(error).__name__,reason=str(error))
