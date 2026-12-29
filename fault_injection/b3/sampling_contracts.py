"""C22 live sampler binding; no observation or RPC can manufacture a PASS."""
import ast
import contextlib
import copy
import hashlib
import inspect
import pathlib
import textwrap

from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current, require, ZERO
from .module_contracts import ModuleContracts
from .sampling_contract_observer import SamplingObserver
from .sampling_contract_join import review_pages
from .stack import source_matches

NAME = 'b3.row24.sampling_noise_bias'
ROLE = 'sampler.exponential_noise'


def method_body(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    definition = tree.body[0]
    body = definition.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    return ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)


def stream_protocol(stream_type):
    expected = dict(wait_stream='self.wait_event(stream.record_event())',
        wait_event='event.wait(self)',
        record_event='if event is None:\n    event = Event()\nevent.record(self)\nreturn event')
    for name, source in expected.items():
        fn = inspect.getattr_static(stream_type, name)
        require(inspect.isfunction(fn) and method_body(fn) == ast.dump(ast.parse(source), include_attributes=False),
            'SAMPLING_STREAM_PROTOCOL_CHANGED:' + name)


def actual_backend(runtime):
    import torch
    import vllm_ascend.sample.sampler as module
    from torch_npu.npu.streams import Stream
    sampler = runtime.runner.sampler
    require(type(sampler).__name__ == 'AscendSampler' and type(sampler).__module__ == module.__name__, 'SAMPLING_REAL_ASCEND_SAMPLER')
    wrapper = module.random_sample
    require(any(obj is module and name == 'random_sample' and fn is wrapper
        for obj, name, fn in runtime.global_bindings), 'SAMPLING_OWNED_DISPATCHER_REQUIRED')
    values = dict(zip(wrapper.__code__.co_freevars, (c.cell_contents for c in wrapper.__closure__ or ())))
    original = values.get('original')
    require(inspect.isfunction(original) and original.__module__ == module.__name__
        and original.__name__ == 'random_sample' and values.get('runtime') is runtime, 'SAMPLING_ORIGINAL_FUNCTION_REQUIRED')
    require(source_matches(runtime, 'sampling.exponential', inspect.getsourcefile(original)), 'SAMPLING_ORIGINAL_SOURCE_CHANGED')
    stream_protocol(Stream)
    def identity(stream):
        require(isinstance(stream, Stream), 'SAMPLING_ACTUAL_STREAM_TYPE')
        return dict(device=str(stream.device), stream=int(stream.npu_stream))
    return module, original, Stream, identity, torch.npu.current_stream


class SamplingContracts(ModuleContracts):
    def begin(self, phase):
        r = self.runtime; current(r)
        require(phase in ('baseline', 'fault', 'restored') and (r.owner is not None) == (phase == 'fault'), 'SAMPLING_CAPTURE_PHASE')
        require(not r.in_step and all(getattr(r, n).observer is None for n in
            ('module_contracts', 'quant_contracts', 'parameter_contracts', 'logits_contracts', 'vision_contracts', 'rope_contracts', 'sampling_contracts')),
            'SAMPLING_CAPTURE_BUSY')
        require(not r.audit()['recovery_required'], 'SAMPLING_RECOVERY_REQUIRED')
        self.phase = phase; self.recipe_name = r.recipe['name'] if phase == 'fault' else None
        require(phase != 'fault' or self.recipe_name == NAME, 'SAMPLING_FAULT_SCOPE')
        pairs = r.target_cache.get(NAME, [])
        require(len(pairs) == 1 and pairs[0][1] is r.runner.sampler, 'SAMPLING_TARGET_REQUIRED')
        site = pairs[0][0]; self.role_sites = {ROLE: [site]}; self.active_sites = sorted(r.indices) if phase == 'fault' else []
        module, original, stream_type, identity, current_stream = actual_backend(r)
        self.original = original; self.sampler = r.runner.sampler; self.refs = []; sources = []
        for obj, name in ((module, 'random_sample'), (module, 'global_stream'), (module, 'npu_stream_switch'),
                (stream_type, 'wait_stream'), (stream_type, 'record_event'), (stream_type, 'wait_event'),
                (r.runner.sampler, 'forward'), (r.runner, 'sample_tokens')):
            fn = getattr(obj, name); target = getattr(fn, '__func__', fn)
            require(inspect.isfunction(target), 'SAMPLING_CALLABLE_REQUIRED:' + name)
            self.refs.append((obj, name, target, getattr(fn, '__self__', None)))
            path = inspect.getsourcefile(target); require(path, 'SAMPLING_SOURCE_REQUIRED')
            sources.append(dict(source_path=path, source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
        path = inspect.getsourcefile(original)
        sources.append(dict(source_path=path, source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
        self.sources = {site: sources}
        self.observer = SamplingObserver(r.model, r.runner, rank=r.rank, max_events=100000, max_bytes=128*1024*1024)
        self.observer.configure(original, stream_type, identity, current_stream, 'noise_bias' if phase == 'fault' else None)
        return dict(rank=r.rank, phase=phase, roles=self.role_sites, capture_id=self.observer.capture_id)

    def sample_scope(self, args, kwargs):
        return contextlib.nullcontext() if self.observer is None else self.observer.scope('sample_tokens', args, kwargs)

    def stop(self):
        report = super().stop(); r = self.runtime
        report.update(schema='dcat.sampling-contract-observation.v1', handler='noise_bias' if self.phase == 'fault' else None,
            counts=None if self.phase != 'fault' else {s: r.counts[i].detach().cpu().tolist() for s, i in r.indices.items()})
        report['sha256'] = fingerprint({k: v for k, v in report.items() if k != 'sha256'})
        return report

    def check_current(self, *, bound=True):
        refs = self.bound_refs if bound else self.refs
        sources = self.bound_sources if bound else self.sources
        require(refs and sources and self.runtime.runner.sampler is self.sampler, 'SAMPLING_LIVE_OBJECT_CHANGED')
        require(actual_backend(self.runtime)[1] is self.original, 'SAMPLING_ORIGINAL_CHANGED')
        for obj, name, target, owner in refs:
            fn = getattr(obj, name)
            require(getattr(fn, '__func__', fn) is target and getattr(fn, '__self__', None) is owner, 'SAMPLING_CALLABLE_CHANGED')
        for rows in sources.values():
            for row in rows:
                require(hashlib.sha256(pathlib.Path(row['source_path']).read_bytes()).hexdigest() == row['source_sha256'], 'SAMPLING_SOURCE_CHANGED')


def review(report):
    require(report['sha256'] == fingerprint({k: v for k, v in report.items() if k != 'sha256'}), 'SAMPLING_REPORT_SHA')
    require(report['complete'] and not report['errors'], 'SAMPLING_CAPTURE_INCOMPLETE')
    proof = review_pages(report['pages'], report['handler'])
    if report['phase'] == 'fault':
        require(report['recipe_name'] == NAME and report['active_sites'] == report['roles'][ROLE], 'SAMPLING_FAULT_TARGETS')
        require(report['counts'] and all(c[0] == c[1] > 0 and c[2] == 0 for c in report['counts'].values()), 'SAMPLING_FAULT_COUNTS')
    return proof


def bind(runtime):
    p = runtime.sampling_contracts; store = runtime.contract_store; reason = None; proof = None; record = None
    try:
        require(runtime.owner is None and not runtime.in_step, 'SAMPLING_BIND_IDLE'); current(runtime); p.check_current(bound=False)
        require(store.foundation()['status'] == 'PASS' and p.last_report and p.last_report['phase'] == 'baseline', 'SAMPLING_BASELINE_REQUIRED')
        proof = review(p.last_report); audit = runtime.audit()
        require(not audit['recovery_required'] and all(audit[k] == 0 for k in ZERO), 'SAMPLING_BIND_AUDIT_NONZERO')
        evidence = dict(inputs=[proof['frame_sha256']], outputs=[p.last_report['sha256']], consumer=[proof['sha256']],
            recovery_boundary=[fingerprint(audit), store.bindings['C38']['binding_sha256']], invalidation=[fingerprint(p.sources)])
        record = dict(status='PASS', layer=REGISTRY['contracts']['C22']['fixed_layer'], deployment_sha256=store.identity,
            boot_id=runtime.boot_id, inventory_sha256=store.inventory['sha256'], proofs=evidence, source_identity_sha256=fingerprint(p.sources),
            sites=[dict(site_id=s, evidence_sha256=[proof['sha256']]) for s in p.role_sites[ROLE]], mutation_recovery_tested=False, qualification_granted=False)
        copy.deepcopy(store).record('C22', record)
    except Exception as error:
        reason = str(error) or type(error).__name__
    rows = runtime.exchange(dict(rank=runtime.rank, members=list(runtime.group.members), reason=reason,
        frames=None if proof is None else proof['frame_sha256'], roles=fingerprint(p.role_sites), sources=fingerprint(p.sources)))
    require(len(rows) == len(runtime.group.members) and {x['rank'] for x in rows} == set(runtime.group.members)
        and all(x['reason'] is None and x['members'] == list(runtime.group.members) for x in rows)
        and all(len({x[k] for x in rows}) == 1 for k in ('frames', 'roles', 'sources')), 'SAMPLING_ALL_RANK_BINDING_REFUSED:' + str(rows))
    store.record('C22', record); store.record_role(ROLE, sites=p.role_sites[ROLE], proof_sha256=[proof['sha256']])
    p.bound_refs = list(p.refs); p.bound_sources = copy.deepcopy(p.sources)
    return dict(rank=runtime.rank, binding=store.bindings['C22'], qualification_granted=False)


def check_bound(runtime):
    store = runtime.contract_store
    if store.bindings['C22']['status'] == 'PASS':
        try:
            runtime.sampling_contracts.check_current()
        except Exception as error:
            store.observe_failure('C22', str(error)); store.roles.pop(ROLE, None); raise
