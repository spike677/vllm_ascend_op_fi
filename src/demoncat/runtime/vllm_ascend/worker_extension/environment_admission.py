"""Separate environment qualification from per-mechanism technical applicability.

No imports of model code, library loading, hooks, permits, writes or recovery.
The trusted initializer supplies a SHA-pinned technical review. Live targets
are inspected, never executed. A missing review cannot authorize a mechanism.
"""
from copy import deepcopy
import hashlib
import inspect
from pathlib import Path
import sys
import types


def validate_review(review, mechanisms):
    from dcatpfi_tools.records import hexsha
    if type(review) is not dict or set(review)!=set(mechanisms):
        raise ValueError('TECHNICAL_REVIEW_EXACT_MECHANISMS_REQUIRED')
    for name,spec in review.items():
        if type(spec) is not dict or set(spec)!={'reviewed','review_sha256','targets','constraints','native_roles','native_abi'}:
            raise ValueError('TECHNICAL_REVIEW_SCHEMA:'+name)
        if spec['reviewed'] is not True or not hexsha(spec['review_sha256']) or type(spec['targets']) is not list or not spec['targets']:
            raise ValueError('TECHNICAL_REVIEW_PROOF_REQUIRED:'+name)
        if type(spec['constraints']) is not dict or any(k not in ('tp','eager','dtype','pp','dp') for k in spec['constraints']):
            raise ValueError('TECHNICAL_CONSTRAINTS_INVALID:'+name)
        if type(spec['native_roles']) is not list or len(set(spec['native_roles']))!=len(spec['native_roles']) or set(spec['native_roles'])-{'postwrite','hccl_quant','hccl_observe'}:
            raise ValueError('TECHNICAL_NATIVE_ROLES_INVALID:'+name)
        required={'41.tail_column':{'postwrite'},'26.fia_destination':{'postwrite'},
                  '20.buffer_substitute':{'postwrite'},'external.row38_hccl_int8':{'hccl_quant'}}.get(name,set())
        if not required.issubset(spec['native_roles']):
            raise ValueError('TECHNICAL_NATIVE_ROLES_MISSING:'+name)
        if type(spec['native_abi']) is not dict or set(spec['native_abi'])!=set(spec['native_roles']):
            raise ValueError('TECHNICAL_NATIVE_ABI_REQUIRED:'+name)
        for abi in spec['native_abi'].values():
            if type(abi) is not dict or set(abi)!={'cann','torch','torch_npu'} or any(type(v) is not str or not v for v in abi.values()):
                raise ValueError('TECHNICAL_NATIVE_ABI_INVALID:'+name)
        for target in spec['targets']:
            if type(target) is not dict or set(target)!={'root','module_path','attribute','expected'}:
                raise ValueError('TECHNICAL_TARGET_SCHEMA:'+name)
            if target['root'] not in ('model','runner','python_module') or type(target['module_path']) is not str or type(target['attribute']) is not str or not target['attribute']:
                raise ValueError('TECHNICAL_TARGET_PATH_INVALID:'+name)
            expected=target['expected']
            if type(expected) is not dict or set(expected)!={'module','qualname','signature','source_sha256'} or not hexsha(expected['source_sha256']) or any(type(expected[k]) is not str or not expected[k] for k in ('module','qualname','signature')):
                raise ValueError('TECHNICAL_TARGET_PROOF_INVALID:'+name)


def capability_fields(registration, environment=None):
    environment=environment or (registration or {}).get('environment_admission')
    if environment is None:return {}
    return dict(environment_admission=deepcopy(environment),
                environment_status=environment['environment_status'],
                product_qualified=bool(registration and environment['qualification_granted']))


def annotate_capability(row, worker, mechanism, registration):
    from .formal_registration import environment_assessment
    environment=(registration or {}).get('environment_admission') or environment_assessment(worker,mechanism)
    row.update(capability_fields(registration,environment))
    if environment:
        if not environment['technical']['applicable']:
            row['status']='MECHANISM_NOT_APPLICABLE'
        elif environment['environment_status']=='UNVERIFIED_ENVIRONMENT':
            row['status']='UNVERIFIED_ENVIRONMENT'
    return row


def all_rank_environment(rows):
    """Admission metadata only. Existing lifecycle/collectives are untouched."""
    values=[r.get('environment_admission') for r in rows]
    if not any(v is not None for v in values):return None
    if any(v!=values[0] for v in values):
        raise ValueError('ENVIRONMENT_ADMISSION_RANK_MISMATCH')
    return deepcopy(values[0])


def status_fields(client):
    environment=getattr(client,'_environment_admission',None)
    if environment is None:return {}
    return dict(environment_admission=deepcopy(environment),environment_status=environment['environment_status'],
                product_qualified=bool(client.registration and environment['qualification_granted']))


def environment_report(expected, actual, fields):
    differences = {key: dict(expected=deepcopy(expected.get(key)), actual=deepcopy(actual.get(key)))
                   for key in fields if expected.get(key) != actual.get(key)}
    missing = [key for key in fields if actual.get(key) is None or actual.get(key) == '' or actual.get(key) == {}]
    return dict(environment_status='UNVERIFIED_ENVIRONMENT' if differences or missing else 'VERIFIED_ENVIRONMENT',
                environment_message='未验证环境' if differences or missing else '已验证环境',
                environment_differences=differences, missing_identity_fields=missing,
                chip_model=actual.get('hardware_device_name'),
                qualification_granted=not differences and not missing)


def _target(worker, item):
    root = item['root']
    if root == 'model':
        model = worker.model_runner.model
        value = dict(model.named_modules()).get(item['module_path'])
    elif root == 'runner':
        value = worker.model_runner
    elif root == 'python_module':
        value = sys.modules.get(item['module_path'])
    else:
        raise ValueError('TECHNICAL_TARGET_ROOT_INVALID')
    if value is None:
        raise ValueError('TARGET_MODULE_MISSING')
    # A fixed reviewed path, not a user expression or an import instruction.
    for part in item['attribute'].split('.'):
        if not part.isidentifier():
            raise ValueError('TECHNICAL_ATTRIBUTE_INVALID')
        static = inspect.getattr_static(value, part, None)
        if isinstance(static, property):
            raise ValueError('TARGET_PROPERTY_NOT_INSPECTED')
        value = getattr(value, part, None)
        if value is None:
            raise ValueError('TARGET_CALLABLE_MISSING')
    return value


def observe_callable(worker, item):
    value = _target(worker, item)
    if type(value) is types.MethodType:
        owner = value.__self__
        class_value = inspect.getattr_static(type(owner), item['attribute'].rsplit('.',1)[-1], None)
        if class_value is not value.__func__:
            raise ValueError('TARGET_INSTANCE_WRAPPER_UNREVIEWED')
        value = value.__func__
    if type(value) is not types.FunctionType or hasattr(value, '__wrapped__'):
        raise ValueError('TARGET_CALLABLE_WRAPPER_UNREVIEWED')
    path = inspect.getsourcefile(value)
    if not path:
        raise ValueError('TARGET_SOURCE_UNOBSERVED')
    return dict(module=value.__module__, qualname=value.__qualname__,
                signature=str(inspect.signature(value, follow_wrapped=False)),
                source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def assess_technical(worker, mechanism, spec, actual, native_paths, native_sha256):
    """Return a mechanism-local refusal; never reject unrelated mechanisms."""
    reasons = []; observations = []
    if type(spec) is not dict or spec.get('reviewed') is not True:
        return dict(applicable=False, reasons=['TECHNICAL_REVIEW_MISSING'], observations=[])
    targets = spec.get('targets')
    if type(targets) is not list or not targets:
        return dict(applicable=False, reasons=['TECHNICAL_TARGETS_MISSING'], observations=[])
    for item in targets:
        try:
            observed = observe_callable(worker, item)
            changed = [key for key in ('module', 'qualname', 'signature', 'source_sha256')
                       if observed[key] != item['expected'].get(key)]
            observations.append(dict(target={k:item[k] for k in ('root','module_path','attribute')},
                                     observed=observed, differences=changed))
            reasons += ['TARGET_'+key.upper()+'_MISMATCH' for key in changed]
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
            reasons.append(str(error))
    # These are technical structural requirements, independent of L3 identity.
    for field, expected in spec.get('constraints', {}).items():
        if actual.get(field) != expected:
            reasons.append('TECHNICAL_CONSTRAINT_MISMATCH:'+field)
    for role in spec.get('native_roles', []):
        abi = spec.get('native_abi', {}).get(role, {})
        if not abi or any(actual.get(k) != abi.get(k) for k in ('cann','torch','torch_npu')):
            reasons.append('NATIVE_CANN_OR_ABI_MISMATCH:'+role)
            continue
        try:
            path = native_paths[role]
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != native_sha256[role]:
                reasons.append('NATIVE_SOURCE_SHA_MISMATCH:'+role)
        except (KeyError, OSError, TypeError):
            reasons.append('NATIVE_LIBRARY_UNAVAILABLE:'+role)
    return dict(mechanism=mechanism, applicable=not reasons,
                reasons=sorted(set(reasons)), observations=observations)


def decision(worker, mechanism, expected, actual, fields, spec, native_paths, native_sha256):
    report = environment_report(expected, actual, fields)
    technical = assess_technical(worker, mechanism, spec, actual, native_paths, native_sha256)
    report.update(technical=technical, applicability='AVAILABLE' if technical['applicable'] else 'NOT_APPLICABLE',
                  applicability_message='当前环境可运行' if technical['applicable'] else '当前环境不适用')
    report['qualification_granted'] &= technical['applicable']
    return report
