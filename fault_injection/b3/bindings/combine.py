"""Bind live EP implementations and validate post-routing operand ownership."""
import ast
import inspect
import textwrap
import torch

from ..quant import same
from ..quant_squeeze import validate_spans
from ..quant_squeeze_v2 import require
from ..service_dispatch_ops import Dispatch, active_overflow

_METHODS = {
    'ALLGATHER': ('AllGatherCommImpl', 'TokenDispatcherWithAllGather', 'all_gather'),
    'ALLTOALL': ('AlltoAllCommImpl', 'TokenDispatcherWithAll2AllV', 'all_to_all_v'),
    'FUSED_MC2': ('FusedMC2CommImpl', 'TokenDispatcherWithMC2', 'fused_mc2'),
    'MC2': ('MC2CommImpl', 'TokenDispatcherWithMC2', 'mc2'),
}


def fused_interface(method):
    """Prove the two supported readers of the selected top-k, never the hidden combine."""
    def calls(key):
        fn = getattr(method, key)
        require(getattr(fn,'__func__',None) is getattr(type(method),key),'MOE_FOREIGN_ENTRY')
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        return {ast.unparse(n.func):n for n in ast.walk(tree) if isinstance(n,ast.Call)}
    inspect.signature(method.fused_experts).bind(fused_experts_input=None)
    inspect.signature(method._apply_cann_mega_moe).bind(None,None,is_decode_only_node=False)
    readers = calls('fused_experts')
    kernel = calls('_apply_cann_mega_moe')
    plain = readers['torch.ops._C_ascend.dispatch_ffn_combine']
    args = {v.arg:ast.unparse(v.value) for v in plain.keywords}
    require(ast.unparse(readers['self._apply_cann_mega_moe'].args[0]) == 'fused_experts_input'
            and args['expert_idx'] == 'fused_experts_input.topk_ids'
            and args['probs'] == 'fused_experts_input.topk_weights.to(torch.float32)'
            and ast.unparse(kernel['self.mega_moe'].args[1]) == 'fused_experts_input.topk_ids.to(torch.int32)'
            and 'fused_experts_input.topk_weights.to' in kernel, 'MOE_FUSED_READER')


def methods(owner, dispatch, config, allowed):
    result = {}
    for key, (cls, dispatcher, name) in _METHODS.items():
        if name not in allowed or not hasattr(owner.MoECommType, key):
            continue
        method = owner.get_moe_comm_method(getattr(owner.MoECommType, key), config)
        if method is None:
            continue
        from .a5_device import active,exposed,require_edges
        if name == 'fused_mc2':
            # Unknown fused variants do not disqualify siblings. select() rejects
            # the actual invocation if its source is hidden (e.g. DeepGEMM).
            if type(method) is not getattr(owner, cls, None):
                continue
            try:
                fused_interface(method)
            except (AttributeError, IndexError, KeyError, TypeError, ValueError, OSError, SyntaxError):
                continue
        elif active():
            try:
                exposed(method)
            except ValueError:
                continue
            require_edges('npu_moe_init_routing','npu_moe_token_unpermute')
        token = method.token_dispatcher
        require(type(method) is getattr(owner, cls) and type(token) is getattr(dispatch, dispatcher),
                'MOE_IMPLEMENTATION_DRIFT')
        for obj, fn, args in ((token, 'token_dispatch', ('token_dispatch_input',)),
                              (token, 'token_combine', ('hidden_states', 'combine_metadata')),
                              (method, 'finalize', ('hidden_states','reduce_results','padded_hidden_states_shape'))):
            entry = getattr(obj, fn)
            require(getattr(entry, '__func__', None) is getattr(type(obj), fn), 'MOE_FOREIGN_ENTRY')
            sig = inspect.signature(entry)
            sig.bind(**dict.fromkeys(args))
            require(set(args) <= sig.parameters.keys(), 'MOE_CONSUMER_DRIFT')
        result[name] = (method, token)
    require(result, 'FUSED_SOURCE_UNEXPOSED')
    return result


def select(branches, actual):
    from .a5_device import exposed
    for name, (comm, reader) in branches.items():
        if actual is comm and actual.token_dispatcher is reader:
            exposed(actual, routing=name=='fused_mc2')
            return name
    exposed(actual)
    raise ValueError('MOE_UNSUPPORTED_DISPATCH:' + type(actual).__name__)


def selected_rows(tensor, valid):
    """Only compare scheduled tokens. Padding may contain native NaNs."""
    if len(valid) == len(tensor):
        return tensor
    rows = torch.tensor(valid, dtype=torch.long, device=tensor.device)
    return tensor.index_select(0, rows)


def match_weights(actual, expected, valid):
    if actual.shape != expected.shape or actual.device != expected.device or not valid:
        return False
    active = selected_rows(actual, valid)
    return bool(torch.isfinite(active).all()) and torch.equal(active, selected_rows(expected, valid))


def fused_plan(logical, selected, request, spans, experts):
    """The observable boundary ends at the fused consumer. No invented return map."""
    ids, weights = request.topk_ids, request.topk_weights
    require(ids.ndim == 2 and ids.shape == logical.shape == selected.shape == weights.shape
            and ids.dtype in (torch.int32,torch.int64) and 0 < ids.size(1) <= experts
            and torch.equal(ids,logical), 'MOE_FUSED_SELECTION')
    validate_spans(spans,len(ids))
    valid = tuple(i for s in spans for i in range(s.start,s.stop))
    require(match_weights(weights, selected, valid), 'MOE_FUSED_SELECTION')
    rows = tuple(map(tuple,ids.tolist()))
    mask = getattr(request.routing,'mc2_mask',None)
    require(valid and all(0 <= min(rows[i]) and max(rows[i]) < experts
                          and len(set(rows[i]))==ids.size(1) for i in valid)
            and (mask is None or (mask.dtype == torch.bool and mask.shape == (len(ids),)
                                  and all(mask[i].item() for i in valid))), 'MOE_FUSED_MASK')
    return Dispatch(rows,valid,(),0,experts,tuple(range(experts)),ids.size(1))


def source_plan(branch, logical, request, metadata, spans, experts, selected):
    """Recover the local source token/top-k order, never infer remote receive order."""
    mc2 = branch == 'mc2'
    error = 'MC2_COMBINE_MAPPING_UNPROVEN' if mc2 else 'MOE_RETURN_MAPPING_UNPROVEN'
    require(branch in ('mc2','all_to_all_v') and
            all(isinstance(getattr(request, k, None), torch.Tensor) for k in ('topk_ids', 'topk_weights'))
            and isinstance(getattr(metadata, 'topk_weights', None), torch.Tensor), error)
    physical, weights = request.topk_ids, request.topk_weights
    require(logical.ndim == 2 and logical.shape == physical.shape == weights.shape == selected.shape
            and logical.dtype in (torch.int32, torch.int64) and physical.dtype in (torch.int32, torch.int64)
            and 0 < logical.shape[1] <= experts and torch.equal(logical, physical)
            and same(metadata.topk_weights, weights), error)
    validate_spans(spans, len(logical))
    valid = tuple(i for span in spans for i in range(span.start, span.stop))
    require(match_weights(weights, selected, valid), error)
    ids = tuple(tuple(row) for row in logical.tolist())
    require(valid and all(0 <= min(row) and max(row) < experts and len(set(row)) == len(row)
                          for row in ids), error)
    n, k = logical.shape
    if mc2:
        mask = getattr(metadata, 'mc2_mask', None)
        require(isinstance(getattr(metadata, 'topk_ids', None), torch.Tensor)
                and getattr(getattr(request, 'routing', None), 'expert_map', None) is not None
                and same(metadata.topk_ids, physical) and
                getattr(metadata, 'expert_map', None) is request.routing.expert_map
                and request.routing.expert_map is not None and
                (mask is None or isinstance(mask, torch.Tensor) and mask.shape == (n,) and mask.dtype == torch.bool and
                 all(mask[i].item() for i in valid)), error)
        order = tuple((i, j) for i in range(n) for j in range(k))
    else:
        mapping = metadata.reversed_local_input_permutation_mapping
        require(mapping.shape == (n*k,) and mapping.dtype in (torch.int32, torch.int64)
                and sorted(mapping.tolist()) == list(range(n*k)), error)
        order = tuple(divmod(slot, k) for slot in mapping.tolist())
        keys = [ids[i][j] for i, j in order]
        require(keys == sorted(keys), error)
    return Dispatch(ids, valid, order, 0, experts, tuple(range(experts)), k)


def private_combine(branch, step, kwargs, spec):
    """Only the final weighted reader is eligible, never dispatch or the unweighted inverse."""
    md, plan = step['md'], step['plan']
    if branch == 'mc2':
        key = 'expert_scales'
        require(all(isinstance(kwargs.get(k), torch.Tensor) for k in ('expand_x','expert_ids',key))
                and isinstance(getattr(md, 'topk_ids', None), torch.Tensor)
                and same(kwargs['expert_ids'], md.topk_ids) and
                same(kwargs.get('expand_x'), step['expert_result']) and
                kwargs[key].dtype == torch.float32 and match_weights(kwargs[key], md.topk_weights.float(), plan.valid),
                'MC2_COMBINE_MAPPING_UNPROVEN')
    else:
        key = 'probs'
        if kwargs.get(key) is None:
            return kwargs
        require(branch == 'all_to_all_v' and
                torch.equal(kwargs['sorted_indices'], md.reversed_local_input_permutation_mapping.int())
                and tuple(kwargs['restore_shape']) == tuple(md.hidden_shape_before_permute)
                and match_weights(kwargs[key], md.topk_weights.to(kwargs['permuted_tokens'].dtype), plan.valid),
                'MOE_RETURN_READER')
    require('weighted' not in step, 'MOE_DUPLICATE_READER')
    step['weighted'] = key
    if spec.mode != 'expert_overflow':
        return kwargs
    operand, step['metrics'] = active_overflow(plan, kwargs[key], spec)
    return {**kwargs, key: operand}


def selector_partition(frame, source, prepared, tp, rank, *, already_parallel):
    """Match the native contiguous split and intersect it with scheduled rows.

    Uneven torch.tensor_split gives one extra row to each leading owner.
    MC2 can round up the tail. A wholly synthetic shard has no selector target.
    """
    from ..quant_squeeze import Span
    from ..quant_squeeze_join import local_spans
    routed = prepared.router_logits
    require(type(tp) is int and 0 < tp and type(rank) is int and 0 <= rank < tp
            and type(already_parallel) is bool and source.ndim == routed.ndim == 2
            and source.dtype == routed.dtype and source.shape[1] == routed.shape[1],
            'MOE_TP_SELECTOR_LAYOUT')
    n = len(source)
    scheduled = sum(frame[1].values())
    if already_parallel:
        # A sequence-parallel gate produced its local rows before prepare.
        # Only the native equal contiguous padded partition is supported.
        require(n == (scheduled+tp-1)//tp and len(routed) >= n, 'MOE_SP_PARTITION')
        offset, size, original = rank*n, n, 0
    else:
        full = prepared.padded_hidden_states_shape[0]
        require(full >= n >= scheduled, 'MOE_PREPARE_ROWS')
        width, extra = divmod(full,tp)
        offset = rank*width + min(rank,extra)
        size, original = width+int(rank < extra), offset
        require(len(routed) == size, 'MOE_PREPARE_SHARD')
    ranges = local_spans(*frame,scheduled)
    spans = []
    for r in ranges:
        start, stop = max(offset,r.start)-offset, min(offset+size,r.stop)-offset
        if stop <= start:
            continue
        require(torch.equal(routed[start:stop],source[original+start:original+stop]),
                'MOE_TP_SELECTOR_DRIFT')
        spans.append(Span(r.sequence,start,stop))
    return tuple(spans),original
