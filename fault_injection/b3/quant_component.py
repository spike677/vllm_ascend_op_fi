"""Selected W8A8 execution binding; delegates the existing fault mathematics.

Installation facts select an implementation, not a successful injection. Actual
DQ/QMM pairing and deferred output consumption remain the existing live checks.
"""
from dataclasses import asdict
import functools
import torch
from .component_profile import ComponentCandidate, select_candidate


def candidates(runtime, site, module, prepared_type):
    scheme = module.quant_method.quant_method
    weight = getattr(module, 'weight', None)
    scale = getattr(module, 'weight_scale', None)
    facts = {
        'reviewed_scheme': type(scheme).__name__ == 'AscendW8A8DynamicLinearMethod',
        'unchunked': getattr(module, '_chunk_size', 0) == 0,
        'int8_storage': isinstance(weight, torch.Tensor) and weight.dtype == torch.int8,
        'scale_storage': isinstance(scale, torch.Tensor) and scale.numel() > 0,
        'callable_apply': callable(getattr(scheme, 'apply', None)),
    }
    # Source and prepared-declaration guards have already run in validate_pairs.
    # The retained guards are mandatory even when a family-profile hint matches.
    return (ComponentCandidate('Quantization', 'w8a8_runtime', site, runtime.rank,
        matched_facts=tuple(k for k,v in facts.items() if v) +
            ('site_validation_passed', 'source_guard_passed' if runtime.model_device.type != 'cpu' else 'cpu_fixture_no_source_attestation',
             'prepared_declared' if prepared_type else 'tensor_input'),
        missing_facts=tuple(k for k,v in facts.items() if not v), confidence=1.0),)


class W8A8Component:
    def __init__(self, runtime, site, selected, evidence):
        self.runtime, self.site = runtime, site
        self.selected = dict(selected)
        self.evidence = tuple(asdict(x) for x in evidence)
        self.epoch = None
        self.calls = self.reads = self.inflight = self.clean_count = 0
        self.last_reader = None
        self.last_clean = None

    def bind(self, implementation):
        @functools.wraps(implementation)
        def execute(*args, **kwargs):
            r = self.runtime
            active = (r.owner is not None and not getattr(r, 'daily_suspended', False)
                      and self.site in r.indices and r.recipe['kind'] in ('quant','input','native_input'))
            if not active:return implementation(*args, **kwargs)
            epoch = (r.owner, r.generation)
            if self.epoch != epoch:
                if self.inflight:raise ValueError('COMPONENT_OPERATION_STILL_ACTIVE')
                self.epoch = epoch
                self.calls = self.reads = 0
                self.last_reader = None
            self.calls += 1
            self.inflight += 1
            try:return implementation(*args, **kwargs)
            finally:self.inflight -= 1
        return execute

    def consumed(self, reader):
        r = self.runtime
        if self.epoch != (r.owner, r.generation):
            raise ValueError('COMPONENT_CONSUMER_OWNER_CHANGED')
        self.reads += 1
        self.last_reader = reader

    def before_clean(self):
        if self.inflight:raise ValueError('COMPONENT_EXECUTION_NOT_DRAINED')
        r = self.runtime
        if self.epoch is not None and self.epoch != (r.owner, r.generation):
            raise ValueError('COMPONENT_CLEAN_OWNER_CHANGED')

    def after_clean(self):
        self.before_clean()
        self.clean_count += 1
        self.last_clean = dict(calls=self.calls, numeric_reads=self.reads,
                               owner=self.runtime.owner, generation=self.runtime.generation)
        self.epoch = None
        self.calls = self.reads = 0

    def describe(self):
        return dict(selection=self.selected, facts=list(self.evidence), active=self.epoch is not None,
            calls=self.calls, numeric_reads=self.reads, last_reader=self.last_reader,
            inflight=self.inflight, clean_count=self.clean_count, last_clean=self.last_clean,
            qualification_granted=False)


def select(runtime, site, module, prepared_type):
    evidence = candidates(runtime, site, module, prepared_type)
    selected = select_candidate(evidence)
    if selected['status'] != 'CANDIDATE':raise ValueError(selected['reason'])
    if selected['implementation'] != 'w8a8_runtime':
        raise ValueError('COMPONENT_IMPLEMENTATION_NOT_EXECUTABLE')
    return W8A8Component(runtime, site, selected, evidence)


def consumed(runtime, site, reader):
    binding = getattr(runtime, 'quant_components', {}).get(site)
    if binding is not None:binding.consumed(reader)


def consumed_index(runtime, index, reader):
    bindings = getattr(runtime, 'quant_components', {})
    if not bindings:return
    if runtime.recipe['kind'] not in ('quant','input','native_input'):return
    for site, binding in bindings.items():
        if runtime.indices.get(site) == index:binding.consumed(reader)


def clean(runtime, *, restored=False):
    for binding in getattr(runtime, 'quant_components', {}).values():
        if binding.epoch is not None:
            (binding.after_clean if restored else binding.before_clean)()


def describe(runtime):
    return {site:binding.describe() for site,binding in getattr(runtime, 'quant_components', {}).items()}
