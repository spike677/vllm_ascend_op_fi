"""Trusted deployment routing for 31/34; no new Runtime or permission model."""
import json
from fault_injection.quant_rows_contract import MECHANISMS, QuantRowsOptions
from .serving_context import require

ATTRIBUTE = '_dcat_quant_rows_options'
QWEN3_SHA = '44b1ebbb85a9701cdf754af554af2952f3a9a25d94da219d8ecfd0b7b01dda21'


def configure_quant_rows(worker, *, mechanism, **options):
    """Trusted operator call before attach; not exposed through FaultConfig."""
    require(mechanism in MECHANISMS, 'QUANT_ROWS_UNKNOWN_MECHANISM')
    require(not getattr(worker, '_demoncat_continuous_bindings', {}), 'QUANT_ROWS_CONFIGURE_BEFORE_ATTACH')
    value = QuantRowsOptions(mechanism, **options)
    current = dict(getattr(worker, ATTRIBUTE, {}))
    current[mechanism] = value
    setattr(worker, ATTRIBUTE, current)
    return dict(mechanism=mechanism, qualification_granted=False, options=value.__dict__)


def options_for(worker, mechanism):
    value = getattr(worker, ATTRIBUTE, {}).get(mechanism)
    require(type(value) is QuantRowsOptions and value.mechanism == mechanism, 'QUANT_ROWS_TRUSTED_OPTIONS_REQUIRED')
    return value


def validate_model(worker, mechanism, prompts):
    options_for(worker, mechanism)
    runner = worker.model_runner
    model = runner.model
    kind = (type(model).__module__, type(model).__name__)
    if kind == ('vllm.model_executor.models.qwen3_5', 'Qwen3_5ForConditionalGeneration'):
        from .continuous_model import validate_continuous_model
        return validate_continuous_model(runner, prompts)
    require(kind == ('vllm.model_executor.models.qwen3', 'Qwen3ForCausalLM'), 'QUANT_ROWS_MODEL_NOT_ADAPTED')
    require((type(runner).__module__, type(runner).__name__) == ('vllm_ascend.worker.model_runner_v1', 'NPUModelRunner'),
            'QUANT_ROWS_REVIEWED_RUNNER_REQUIRED')
    require(str(runner.device).split(':')[0] == 'npu' and runner.use_async_scheduling is False
        and runner.speculative_config is None and runner.vllm_config.model_config.enforce_eager is True,
        'QUANT_ROWS_SYNC_EAGER_REQUIRED')
    require(runner.supports_mm_inputs is False and runner.uses_mrope is False
        and runner.enable_prompt_embeds is False and runner.vllm_config.model_config.multimodal_config is None,
        'QUANT_ROWS_REAL_TEXT_ONLY_REQUIRED')
    from .v026_text_observer import PROFILES, _verify_function, _parallel_report
    rows = json.loads(PROFILES['v026_installed_c9c9432b'].read_bytes())['files']
    rows = rows + [dict(path='vllm/model_executor/models/qwen3.py', sha256=QWEN3_SHA)]
    for function in (runner.execute_model, runner.sample_tokens, runner._preprocess, runner._model_forward,
                     model.forward, model.compute_logits, model.embed_input_ids):
        _verify_function(function, rows)
    _parallel_report(runner, rows, 'v026_installed_c9c9432b')
    return 'qwen3'


def make_site(binding, *, fault):
    import torch
    from fault_injection.engines.region_lease import RegionLeases
    from fault_injection.sites.quant_call import QuantCallSite
    def complete(stream):
        event = torch.npu.Event(); event.record(stream); event.synchronize()
    leases = RegionLeases(binding.group['owner'], binding.group['group_generation'],
                          stream=torch.npu.current_stream, complete=complete)
    return QuantCallSite(binding.model, binding.worker.model_runner, fault=fault, region_leases=leases,
                         options=options_for(binding.worker, binding.mechanism))


def request_effects(events):
    """Only serializable bounded summaries; never full activations or weights."""
    keys = ('site', 'ordinal', 'forward', 'shape', 'eligible', 'reason', 'applied', 'changed',
            'changed_elements', 'consumed', 'restored', 'failed', 'consumer_operator',
            'parameter_sha256_before', 'parameter_sha256_after', 'mse', 'saturation_fraction',
            'relative_max_error', 'effect', 'actual_request_effect', 'qmm_boundary')
    calls = [{k: e[k] for k in keys if k in e} for e in events if e.get('eligible')]
    excluded = {}
    for e in events:
        if e.get('eligible'):
            continue
        key = (e['site'], tuple(e['shape']), e.get('reason'))
        row = excluded.setdefault(key, dict(site=e['site'], shape=e['shape'], reason=e.get('reason'),
            observed=0, first_ordinal=e['ordinal'], last_ordinal=e['ordinal']))
        row['observed'] += 1
        row['last_ordinal'] = e['ordinal']
    return dict(qualification_granted=False, observed=len(events), eligible=len(calls),
                calls=calls, ineligible_groups=list(excluded.values()))


def compact_observation(result, events):
    """31/34-only lossless dictionary encoding; retain all eligible call proofs."""
    effect=request_effects(events)
    forwards=result.pop('actual_forward_calls')
    sites=sorted({e['site'] for e in events}|{k for row in forwards for k in row})
    reasons=sorted({e['reason'] for e in events if e.get('reason')})
    si={s:i for i,s in enumerate(sites)};ri={r:i for i,r in enumerate(reasons)}
    groups=effect.pop('ineligible_groups')
    effect.update(schema='quant_rows.calls.v2',site_names=sites,reason_names=reasons,
        forward_calls=[[[si[k],v] for k,v in row.items()] for row in forwards],
        ineligible_rows=[[si[g['site']],g['shape'],ri[g['reason']],g['observed'],g['first_ordinal'],g['last_ordinal']] for g in groups])
    result['quant_rows_effect']=effect
    # Detailed site/reason/shape membership remains losslessly encoded above.
    result['inapplicable_reasons']=[dict(reason=r,observed=sum(g['observed'] for g in groups if g['reason']==r)) for r in reasons]
