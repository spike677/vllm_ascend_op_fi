"""Combine existing provider admission and read-only binding/source probes."""
import importlib.metadata
import inspect
import os
import types
from pathlib import Path
from .environment import assess, fingerprint
from .stack import binding_observation, class_name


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
    runtime.environment_identity = dict(software=software, model_class=class_name(runtime.model),
        runner_class=class_name(runtime.runner), members=list(runtime.group.members), rank=runtime.rank,
        image_digest=os.environ.get('DCAT_IMAGE_DIGEST'),
        device_type=runtime.model_device.type)
    import dcatpfi_tools
    roots = (Path(__file__).parent, Path(dcatpfi_tools.__path__[0]))
    files = {}
    for root, pattern in zip(roots, ('*.py','b3_*.py')):
        for path in sorted(root.glob(pattern)):
            files[root.name + '/' + path.name] = runtime._source_sha(str(path))
    runtime.environment_identity['product_sha256'] = fingerprint(files)


def evaluate(runtime, name, pairs, entry):
    checks = []
    sources = runtime.stack_adapter.recipe_observations.get(name, [])
    for value in sources:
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
        checks.append(dict(status='UNKNOWN' if any(not v.get('admissible') for v in sources) else 'FAIL',
            reason=entry.get('reason', 'PROVIDER_NOT_APPLICABLE'), evidence=dict(provider_admission=False)))
    if runtime.model_device.type != 'npu':
        checks.append(dict(status='UNKNOWN', reason='CPU_SIMULATION_ONLY', evidence={'device':runtime.model_device.type}))
    identity = dict(runtime.environment_identity, capability=name, recipe_sha256=entry.get('recipe_sha256'),
                    targets_sha256=fingerprint(entry.get('targets', [])),
                    sources=[dict(key=v['key'], sha256=v['actual']) for v in sources])
    value = assess(checks=checks, environment=identity)
    value['cache_key'] = fingerprint(dict(environment=identity, boot_id=runtime.boot_id,
        bindings=[c['evidence'] for c in checks if 'checked_bindings' in c['evidence']]))
    return value
