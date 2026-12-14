"""Combine existing provider admission and read-only binding/source probes."""
import importlib.metadata
import hashlib
import inspect
import json
import os
import re
import types
from pathlib import Path
from .environment import assess, fingerprint
from .stack import binding_observation, class_name


def startup_identity(path, expected, image, software, product_files):
    """Consume the install-time model hash receipt, never learn an allowlist.

    The dedicated launcher hashes the read-only model before starting vLLM.
    Bind that receipt to installed product bytes and current package contents;
    it supplies identity only, never validation or capability approval.
    """
    try:
        source=Path(path)
        if not source.is_absolute() or not re.fullmatch(r'[0-9a-f]{64}',expected or ''):
            raise ValueError('STARTUP_IDENTITY_REQUIRED')
        if not re.fullmatch(r'sha256:[0-9a-f]{64}',image or ''):
            raise ValueError('IMAGE_DIGEST_REQUIRED')
        raw=source.read_bytes()
        if len(raw)>4*1024*1024 or hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError('STARTUP_IDENTITY_SHA_MISMATCH')
        receipt=json.loads(raw);artifacts=receipt['model_artifacts']
        digest=hashlib.sha256(json.dumps(artifacts,sort_keys=True).encode()).hexdigest()
        if digest!=receipt['model_artifact_manifest_sha256'] or not artifacts or not any(n.endswith('.safetensors') for n in artifacts):
            raise ValueError('MODEL_ARTIFACT_IDENTITY_UNPROVEN')
        for name,row in artifacts.items():
            if not re.fullmatch(r'[0-9a-f]{64}',row['sha256']) or type(row['bytes']) is not int or row['bytes']<0:
                raise ValueError('MODEL_ARTIFACT_IDENTITY_INVALID')
        from dcatpfi_tools.frozen_identity import installed_content, content_identity
        comparison=content_identity(receipt.get('package_content',{}),installed_content(software),
                                    required=set(software)|set(receipt['software']),versions=software)
        if comparison['state']!='MATCH':
            return dict(status='UNKNOWN',reason='STARTUP_CONTENT_'+comparison['state'],content=comparison)
        for module,sha in product_files.items():
            if receipt['installed'][module]['sha256']!=sha:raise ValueError('STARTUP_PRODUCT_IDENTITY_CHANGED')
        return dict(status='PASS',receipt_sha256=expected,labels=comparison['labels'],
                    evidence=dict(package_content=receipt['package_content'],image_digest=image,
            model_artifact_manifest_sha256=digest,source_manifest_sha256=receipt['source_manifest_sha256']))
    except (TypeError,ValueError,KeyError,OSError) as error:
        return dict(status='UNKNOWN',reason=str(error) or type(error).__name__,
                    evidence=dict(startup_identity_verified=False))


def binding(runtime, obj, name):
    cache = runtime.environment_binding_cache
    key = (id(obj), name)
    if key not in cache:
        try:
            cache[key] = binding_observation(obj, name)
        except (TypeError, OSError) as error:
            cache[key] = dict(admissible=False, reason='BINDING_SOURCE_UNREADABLE',
                              object_type=class_name(obj), name=name, error=type(error).__name__)
    return cache[key]


def initialize(runtime):
    runtime.environment_binding_cache = {}
    software = {}
    for name in ('torch', 'torch-npu', 'vllm', 'vllm-ascend', 'transformers'):
        try:
            software[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            software[name] = None
    runtime.software_labels=software
    runtime.environment_identity = dict(model_class=class_name(runtime.model),
        runner_class=class_name(runtime.runner), members=list(runtime.group.members), rank=runtime.rank,
        image_digest=os.environ.get('DCAT_IMAGE_DIGEST'),
        device_type=runtime.model_device.type)
    import dcatpfi_tools
    roots = (Path(__file__).parent, Path(dcatpfi_tools.__path__[0]))
    files = {}
    installed_files = {}
    for root, pattern in zip(roots, ('*.py','b3_*.py')):
        for path in sorted(root.glob(pattern)):
            files[root.name + '/' + path.name] = runtime._source_sha(str(path))
            prefix='fault_injection.b3' if root.name=='b3' else 'dcatpfi_tools'
            module=prefix if path.stem=='__init__' else prefix+'.'+path.stem
            installed_files[module]=files[root.name + '/' + path.name]
    runtime.environment_identity['product_sha256'] = fingerprint(files)
    runtime.startup_identity_probe=startup_identity(os.environ.get('DCAT_ENVIRONMENT_IDENTITY'),
        os.environ.get('DCAT_ENVIRONMENT_IDENTITY_SHA256'),os.environ.get('DCAT_IMAGE_DIGEST'),software,installed_files)
    if runtime.startup_identity_probe['status']=='PASS':
        runtime.environment_identity.update(runtime.startup_identity_probe['evidence'])


def evaluate(runtime, name, pairs, entry):
    checks = []
    if runtime.model_device.type=='npu':checks.append(runtime.startup_identity_probe)
    sources = runtime.stack_adapter.recipe_observations.get(name, [])
    for value in sources:
        from .daily_policy import source_warning
        warning_only = not value.get('admissible') and source_warning(runtime, value['key'], value)
        if not warning_only:
            checks.append(dict(status='PASS' if value.get('admissible') else 'UNKNOWN',
                reason=None if value.get('admissible') else 'SOURCE_CONTRACT_NOT_PROVEN', evidence=value))
    if entry.get('supported'):
        checks.append(dict(status='PASS', evidence=dict(provider_admission=True, applicability=entry['applicability'])))
        objects = [(runtime.runner, 'execute_model'), (runtime.runner, 'sample_tokens'), (runtime.model, 'compute_logits')]
        objects += [(obj, 'all_reduce' if site == '@tp' else 'forward') for site, obj in pairs]
        binding_checks = []
        for obj, method in objects:
            observation = binding(runtime, obj, method)
            binding_checks.append(dict(status='PASS' if observation['admissible'] else 'UNKNOWN',
                reason=observation['reason'], evidence=observation))
            # CustomOp chooses its real implementation at construction. Check
            # that chosen callable against its own declared class function;
            # an arbitrary closure or another object's bound method is unknown.
            actual = inspect.getattr_static(obj, '_forward_method', None)
            if actual is not None:
                method_name = actual.__func__.__name__ if isinstance(actual, types.MethodType) else None
                declared = inspect.getattr_static(type(obj), method_name, None) if method_name else None
                good = isinstance(actual, types.MethodType) and actual.__self__ is obj and actual.__func__ is declared
                binding_checks.append(dict(status='PASS' if good else 'UNKNOWN', reason=None if good else 'ACTUAL_FORWARD_BINDING_UNPROVEN',
                    evidence=dict(object_type=class_name(obj), method=method_name, function_matches_class=good)))
        distinct = {fingerprint(c):c for c in binding_checks}
        bad = [c for c in binding_checks if c['status'] != 'PASS']
        checks.append(dict(status='UNKNOWN' if bad else 'PASS', reason=bad[0]['reason'] if bad else None,
            evidence=dict(checked_bindings=len(binding_checks), distinct_bindings=list(distinct.values()))))
        if entry['recipe']['kind'] in ('transient','quant','input','matmul','attention','alias','rope'):
            error = getattr(runtime, 'opaque_probe_error', None)
            checks.append(dict(status='UNKNOWN' if error else 'PASS', reason=error,
                               evidence=dict(opaque_consumer_contract=not bool(error))))
    else:
        checks.append(dict(status='UNKNOWN' if entry.get('unreviewed_path') or any(not v.get('admissible') for v in sources) else 'FAIL',
            reason=entry.get('reason', 'PROVIDER_NOT_APPLICABLE'), evidence=dict(provider_admission=False)))
    if runtime.model_device.type != 'npu':
        checks.append(dict(status='UNKNOWN', reason='CPU_SIMULATION_ONLY', evidence={'device':runtime.model_device.type}))
    identity = dict(runtime.environment_identity, capability=name, recipe_sha256=entry.get('recipe_sha256'),
                    targets_sha256=fingerprint(entry.get('targets', [])),
                    sources=[dict(key=v['key'], sha256=v['actual']) for v in sources])
    value = assess(checks=checks, environment=identity)
    value['warnings'] = list(getattr(runtime, 'daily_warnings', []))
    value['cache_key'] = fingerprint(dict(environment=identity, boot_id=runtime.boot_id,
        bindings=[c['evidence'] for c in checks if 'checked_bindings' in c['evidence']]))
    return value
