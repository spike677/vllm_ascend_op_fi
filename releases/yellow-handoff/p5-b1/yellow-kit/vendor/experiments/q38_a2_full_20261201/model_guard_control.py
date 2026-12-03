"""Read-only guard census for the development Worker extension only.

No fault switch, product registration, or model wrapper is installed here.
The existing trusted test bootstrap must already be present.
"""
import inspect
import importlib.util
import json
from pathlib import Path

from model_guard_plan import installed_checks
from model_guard_trace import WorkerModelGuardTrace

ATTRIBUTE = '_q38_development_guard_trace'


def context(worker, frame):
    runtime = vars(worker).get('_demoncat_worker_fault_runtime')
    leases = vars(runtime).get('_leases', {}) if runtime is not None else {}
    rows = []
    for lease in leases.values():
        values = vars(lease)
        rows.append({k: values.get(k) for k in ('owner', 'generation', 'mechanism', 'phase')})
    scheduler = frame.f_locals.get('scheduler_output')
    scheduled = vars(scheduler).get('num_scheduled_tokens') if hasattr(scheduler, '__dict__') else None
    return dict(leases=rows,
                request_ids=sorted(scheduled) if isinstance(scheduled, dict) else None,
                entry=getattr(frame.f_code, 'co_qualname', frame.f_code.co_name))


def model_entries(worker):
    runner = worker.model_runner
    entries = []
    for name in ('execute_model', 'sample_tokens'):
        value = getattr(runner, name, None)
        # Explicit Python methods/functions only. Do not inspect through an
        # arbitrary proxy or follow a speculative __wrapped__ chain.
        function = value.__func__ if inspect.ismethod(value) else value
        if inspect.isfunction(function):
            entries.append(function.__code__)
    if not entries:
        raise ValueError('GUARD_TRACE_ACTUAL_MODEL_ENTRY_UNAVAILABLE')
    return entries


def control(worker, action, options):
    from demoncat.runtime.vllm_ascend.worker_extension.qwen38.bootstrap import authorized
    state = authorized(worker, 'product-acceptance', 'guard_census')
    if state.authority.source != 'BLUE_COMBINATION':
        raise ValueError('GUARD_TRACE_DEVELOPMENT_AUTHORITY_ONLY')
    if action == 'stop':
        if options:
            raise ValueError('GUARD_TRACE_STOP_OPTIONS')
        trace = vars(worker).get(ATTRIBUTE)
        if trace is None:
            raise ValueError('GUARD_TRACE_NOT_ARMED')
        trace.__exit__(None, None, None)
        delattr(worker, ATTRIBUTE)
        return trace.result()
    if action != 'start' or set(options) != {'mechanism'}:
        raise ValueError('GUARD_TRACE_ACTION_OR_OPTIONS')
    mechanism = options['mechanism']
    if mechanism != vars(worker).get('_suite_active') or mechanism not in vars(worker).get('_suite_mechanisms', ()):
        raise ValueError('GUARD_TRACE_SELECTED_MECHANISM_REQUIRED')
    if ATTRIBUTE in vars(worker):
        raise ValueError('GUARD_TRACE_ALREADY_ARMED')
    from demoncat.runtime.vllm_ascend import worker_extension
    import fault_injection
    root = Path(fault_injection.__file__).resolve().parent.parent
    demoncat_root = Path(worker_extension.__file__).resolve().parents[4]
    if root != demoncat_root or '/source' in root.as_posix():
        raise ValueError('GUARD_TRACE_INSTALLED_PACKAGES_REQUIRED')
    for package in ('demoncat_fault39', 'engineering_closure'):
        spec=importlib.util.find_spec(package)
        if spec is None or spec.origin is None or Path(spec.origin).resolve().parent.parent != root:
            raise ValueError('GUARD_TRACE_IMPORTED_PACKAGE_ROOT_MISMATCH:'+package)
    source = Path('/source')
    manifest = json.loads((source/'source_manifest.json').read_bytes())
    scope = json.loads((source/'experiments/q38_a2_full_20261201/execution-scope-migrated-20261202.json').read_bytes())
    rows = [r for r in scope['rows'] if r['mechanism'] == mechanism]
    if len(rows) != 1:
        raise ValueError('GUARD_TRACE_EXACT_SCOPE_REQUIRED')
    checks = installed_checks(root, rows[0]['dependencies'], manifest)
    trace = WorkerModelGuardTrace(root, checks, mechanism=mechanism, owner=None,
        rank=worker.rank, step=None, limit=8192, entry_codes=model_entries(worker),
        context_reader=lambda frame: context(worker, frame))
    trace.__enter__()
    setattr(worker, ATTRIBUTE, trace)
    return dict(status='READ_ONLY_MODEL_GUARD_CENSUS_ARMED', rank=worker.rank,
                mechanism=mechanism, candidate_check_lines=len(checks),
                qualification_granted=False)
