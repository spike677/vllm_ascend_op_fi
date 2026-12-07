"""Pure C04/C05 joins. No admission, tensor writes or inferred defaults.

An adapter must supply live apply boundaries, full dispatch events and actual
scalar options. Missing Prepared producers remain unknown; this float-path
checker does not claim C06. This module is not yet wired into the live store.
"""
from .contract_dataflow import DataflowIndex, tensor_key
from .foundation_binding import require
from .module_contracts import RULES
from .environment import fingerprint

DQ = 'npu::npu_dynamic_quant(Tensor input, *, Tensor? smooth_scales=None, Tensor? group_index=None, int? dst_type=None, str quant_mode="pertoken", float dst_type_max=0.) -> (Tensor, Tensor)'
QMM = 'npu::npu_quant_matmul(Tensor x1, Tensor x2, Tensor scale, *, Tensor? offset=None, Tensor? pertoken_scale=None, Tensor? bias=None, int? output_dtype=None, int? x1_dtype=None, int? x2_dtype=None, int? pertoken_scale_dtype=None, int? scale_dtype=None, int[]? group_sizes=None, Tensor? y_scale=None) -> Tensor'
SWIGLU = 'npu::npu_swiglu(Tensor input, int dim=-1) -> Tensor'
ALL_REDUCE = 'vllm::all_reduce(Tensor tensor, str group_name) -> Tensor'


def quant_rules():
    from .contract_dataflow import SchemaRule
    return (*RULES, SchemaRule(SWIGLU, 'numeric', ('input',)),
            SchemaRule(ALL_REDUCE, 'numeric', ('tensor',)))


def one(values, name):
    found = values.get(name, [])
    require(len(found) == 1, 'QUANT_SINGLE_ARGUMENT_REQUIRED:' + name)
    tensor_key(found[0])
    return found[0]


def same(left, right, reason):
    require(tensor_key(left) == tensor_key(right), reason)


def join_float_apply(begin, end, events, *, scheduled_tokens, handler=None):
    """Review one observed scheme.apply; callers must also seal full pages."""
    require(begin['kind'] == 'quant_apply_begin' and end['kind'] == 'quant_apply_end', 'QUANT_APPLY_BOUNDARY')
    require(begin['frame'] == end['frame'] and begin['site'] == end['site'] and
            begin['apply_call_id'] == end['apply_call_id'] and begin['sequence'] < end['sequence'], 'QUANT_APPLY_JOIN')
    require(begin['layer_is_target'] and begin['input_kind'] == 'float', 'QUANT_FLOAT_APPLY_REQUIRED')
    source = one(begin['inputs'], 'x')
    require(len(source['shape']) == 2 and source['shape'][0] == scheduled_tokens > 0, 'QUANT_VALID_ROWS_UNPROVEN')
    require(source['dtype'] in ('torch.bfloat16', 'torch.float16', 'torch.float32'), 'QUANT_FLOAT_DTYPE_REQUIRED')
    calls = [e for e in events if begin['sequence'] < e['sequence'] < end['sequence'] and
             e['kind'] == 'operator' and e['frame'] == begin['frame'] and
             e.get('module_stack', [])[-1:] == [begin['site']]]
    dqs = [e for e in calls if e['schema'] == DQ]
    qmms = [e for e in calls if e['schema'] == QMM]
    require(len(dqs) == len(qmms) == 1, 'QUANT_SINGLE_DQ_QMM_REQUIRED')
    dq, qmm = dqs[0], qmms[0]
    require(dq['sequence'] < qmm['sequence'], 'QUANT_PAIR_ORDER')
    # An actual scalar record is mandatory. Schema defaults do not prove the
    # arguments used by this call. An adapter resolves dtype enums explicitly.
    for call in (dq, qmm):
        require(call.get('actual_options_complete') is True and isinstance(call.get('actual_options'), dict),
                'QUANT_ACTUAL_OPTIONS_REQUIRED')
    require(dq['actual_options'] == dict(dst_type='torch.int8', quant_mode='pertoken', dst_type_max=0.0),
            'QUANT_ACTUAL_DST_TYPE_OR_MODE')
    require(qmm['actual_options'] == dict(output_dtype=source['dtype'], x1_dtype=None, x2_dtype=None,
            pertoken_scale_dtype=None, scale_dtype=None, group_sizes=None), 'QUANT_ACTUAL_OUTPUT_DTYPE_OR_OPTIONS')
    require(all(not dq['inputs'].get(k) for k in ('smooth_scales', 'group_index')) and
            all(not qmm['inputs'].get(k) for k in ('offset', 'y_scale')), 'QUANT_UNREVIEWED_OPTIONAL_TENSOR')
    dq_source = one(dq['inputs'], 'input')
    if handler == 'input_gain':
        require(dq_source['shape'] == source['shape'] and dq_source['dtype'] == source['dtype'] and
                dq_source['storage_id'] != source['storage_id'], 'QUANT_PRIVATE_FLOAT_INPUT_REQUIRED')
    else:
        same(source, dq_source, 'QUANT_DQ_FLOAT_SOURCE_JOIN')
    require(len(dq['outputs']) == 2 and len(qmm['outputs']) == 1, 'QUANT_RETURN_STRUCTURE')
    quantized, scale = dq['outputs']
    actual_q, actual_s = one(qmm['inputs'], 'x1'), one(qmm['inputs'], 'pertoken_scale')
    replaced_pair = handler in ('saturation', 'requant', 'floor', 'batch')
    if not replaced_pair:
        same(quantized, actual_q, 'QUANT_QMM_QUANTIZED_JOIN')
    if not replaced_pair and handler not in ('scale_over', 'scale_transfer'):
        same(scale, actual_s, 'QUANT_QMM_SCALE_JOIN')
    for before, after in ((quantized, actual_q), (scale, actual_s)):
        require(before['shape'] == after['shape'] and before['dtype'] == after['dtype'], 'QUANT_PRIVATE_PAIR_LAYOUT')
    require(quantized['shape'] == source['shape'] and quantized['dtype'] == 'torch.int8', 'QUANT_QUANTIZED_LAYOUT')
    require(scale['shape'] == [scheduled_tokens] and scale['dtype'] == 'torch.float32', 'QUANT_SCALE_LAYOUT')
    weight, wscale = one(qmm['inputs'], 'x2'), one(qmm['inputs'], 'scale')
    same(weight, one(begin['inputs'], 'weight'), 'QUANT_WEIGHT_IDENTITY')
    same(wscale, one(begin['inputs'], 'weight_scale'), 'QUANT_WEIGHT_SCALE_IDENTITY')
    require(len(weight['shape']) == 2 and weight['shape'][0] == source['shape'][1] and
            weight['dtype'] == 'torch.int8', 'QUANT_WEIGHT_LAYOUT')
    require(wscale['shape'] == [weight['shape'][1]], 'QUANT_WEIGHT_SCALE_LAYOUT')
    require(qmm['inputs'].get('bias', []) == begin['inputs'].get('bias', []), 'QUANT_BIAS_IDENTITY')
    output = qmm['outputs'][0]
    require(output['shape'] == [scheduled_tokens, weight['shape'][1]] and output['dtype'] == source['dtype'],
            'QUANT_QMM_OUTPUT_LAYOUT')
    require(len(end['outputs']) == 1, 'QUANT_APPLY_RETURN_STRUCTURE')
    if handler == 'requant_output':
        require(output['shape'] == end['outputs'][0]['shape'] and output['dtype'] == end['outputs'][0]['dtype'] and
                output['storage_id'] != end['outputs'][0]['storage_id'], 'QUANT_PRIVATE_OUTPUT_REQUIRED')
    else:
        same(output, end['outputs'][0], 'QUANT_APPLY_OUTPUT_JOIN')
    proof = dict(site=begin['site'], frame=begin['frame'], apply_call_id=begin['apply_call_id'],
                 dq_sequence=dq['sequence'], qmm_sequence=qmm['sequence'],
                 options=[dq['actual_options'], qmm['actual_options']], branch='float',
                 C06_observed=False, qualification_granted=False, handler=handler,
                 actual_pair=[actual_q, actual_s], runtime_pair_guard_required=handler is not None)
    proof['sha256'] = fingerprint(proof)
    return proof


def review_float_pages(pages, required_sites, *, handler=None, group_name=None):
    index = DataflowIndex(pages, quant_rules())
    opened, pairs = {}, []
    for event in index.events:
        if event['kind'] == 'quant_apply_begin':
            key = event['apply_call_id']
            require(key not in opened, 'QUANT_APPLY_CALL_REUSED')
            opened[key] = event
        elif event['kind'] == 'quant_apply_end':
            begin = opened.pop(event['apply_call_id'], None)
            require(begin is not None, 'QUANT_APPLY_BEGIN_MISSING')
            notices = index.frames[begin['frame']].get('scheduler_notices', [])
            require(len(notices) == 1 and notices[0] and all(type(n) is int and n > 0 for n in notices[0].values()),
                    'QUANT_SCHEDULER_ROWS_REQUIRED')
            proof = join_float_apply(begin, event, index.events, scheduled_tokens=sum(notices[0].values()), handler=handler)
            producers = [e for e in index.events if e['kind'] == 'module_output' and
                         e.get('apply_call_id') == begin['apply_call_id'] and e['site'] == begin['site'] and
                         e['frame'] == begin['frame'] and e['sequence'] == event['sequence'] + 1]
            require(len(producers) == 1 and producers[0]['outputs'] == event['outputs'], 'QUANT_RETURN_PRODUCER_REQUIRED')
            joined = index.consumers(producers[0]['sequence'], stop_at_first_numeric=True)
            require(joined['status'] == 'OBSERVED', 'QUANT_OUTPUT_NUMERIC_READ_UNPROVEN:' + begin['site'] + ':' + str(joined['blockers']))
            consumer = index.events[joined['consumers'][0]['consumer']['sequence']]
            if consumer['schema'] == ALL_REDUCE:
                require(group_name and consumer.get('actual_options_complete') is True and
                        consumer['actual_options'] == dict(group_name=group_name), 'QUANT_TP_CONSUMER_GROUP_UNPROVEN')
            proof['read'] = joined
            pairs.append(proof)
    require(not opened, 'QUANT_APPLY_END_MISSING')
    require({p['site'] for p in pairs} == set(required_sites), 'QUANT_APPLY_TARGET_COVERAGE')
    return dict(status='OBSERVED', pairs=pairs, C06_observed=False, injection_allowed=False,
                qualification_granted=False, sha256=fingerprint(pairs))
