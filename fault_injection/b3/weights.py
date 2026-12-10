"""Owned parameter regions; all validation and backups precede the first write."""
import inspect
import torch
from . import generic, primitives
from .storage import Snapshot, DenseRegionSnapshot
from .quant import SCHEME_SHA
from .stack import source_matches


def require(ok, code):
    if not ok:
        raise ValueError(code)


def vocabulary_rows(module, modules, token_ids):
    weight = module.weight
    require(weight.dtype in (torch.bfloat16, torch.float16, torch.float32) and
            weight.ndim == 2 and weight.is_contiguous() and not weight.requires_grad,
            'B3_LM_HEAD_DENSE_FLOAT_REQUIRED')
    require(type(module.quant_method).__name__ == 'UnquantizedEmbeddingMethod',
            'B3_LM_HEAD_UNQUANTIZED_REQUIRED')
    shard = module.shard_indices
    start, end = shard.org_vocab_start_index, shard.org_vocab_end_index
    require(type(start) is int and type(end) is int and 0 <= start < end and end-start <= weight.shape[0],
            'B3_LM_HEAD_VOCABULARY_BOUNDS')
    require(len(set(token_ids)) == len(token_ids) and all(type(t) is int and t >= 0 for t in token_ids),
            'B3_LM_HEAD_TOKEN_IDS')
    require(not any(p.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
        for name, m in modules.items() if 'embed_tokens' in name for p in m.parameters(recurse=False)),
        'B3_LM_HEAD_TIED_EMBEDDING_REFUSED')
    local = sorted(t-start for t in token_ids if start <= t < end)
    require(not local or local == list(range(local[0], local[-1]+1)), 'B3_LM_HEAD_CONTIGUOUS_ROWS_REQUIRED')
    return local


def prepare_metadata(runtime, pairs):
    """Immutable startup scales and source identities, never recomputed in hooks."""
    result = {}
    for site, module in pairs:
        scale = getattr(module, 'weight_scale', None)
        derived = getattr(module, 'weight_scale_fp32', None)
        if scale is None or derived is None:
            continue
        require(scale.dtype == torch.bfloat16 and scale.is_contiguous() and not scale.requires_grad,
                'B3_WEIGHT_SCALE_LAYOUT')
        require(derived.dtype == torch.float32 and derived.is_contiguous() and
                torch.equal(derived, scale.float()), 'B3_WEIGHT_SCALE_DERIVED_CHANGED')
        scheme = module.quant_method.quant_method
        require(type(scheme).__name__ == 'AscendW8A8DynamicLinearMethod' and getattr(module, '_chunk_size', 0) == 0,
                'B3_WEIGHT_SCALE_SCHEME_CHANGED')
        if scale.device.type != 'cpu':
            require(source_matches(runtime,'quant.dynamic',inspect.getsourcefile(type(scheme))),
                    'B3_WEIGHT_SCALE_SOURCE_CHANGED')
        maximum = scale.detach().float().abs().amax()
        require(bool(torch.isfinite(maximum)) and float(maximum) > 0, 'B3_WEIGHT_SCALE_EMPTY_OR_NONFINITE')
        result[site] = dict(scale=scale, derived=derived, maximum=maximum)
    return result


def activate(runtime, pairs):
    definition = runtime.recipe
    budget = definition['snapshot_cap_bytes']
    plan, readers, guards = [], {}, {}
    for site, module in pairs:
        index = runtime.indices[site]
        handler = definition['handler']
        weight = module.weight
        if handler == 'weight_scale':
            meta = runtime.weight_metadata.get(site)
            require(meta is not None and module.weight_scale is meta['scale'] and
                    module.weight_scale_fp32 is meta['derived'], 'B3_WEIGHT_SCALE_BINDING_CHANGED')
            require(torch.equal(meta['derived'], meta['scale'].float()), 'B3_WEIGHT_SCALE_DERIVED_CHANGED')
            replacement = (torch.ones_like(meta['scale'], dtype=torch.float32) * meta['maximum'] * 64).to(meta['scale'].dtype)
            for target, value in ((meta['scale'], replacement), (meta['derived'], replacement.float())):
                plan.append((index, target, value, DenseRegionSnapshot))
            readers[meta['scale'].untyped_storage().data_ptr()] = index
        elif handler == 'vocabulary_zero':
            local = vocabulary_rows(module, runtime.modules, definition['token_ids'])
            if weight.device.type != 'cpu':
                import torch_npu
                require(int(torch_npu.get_npu_format(weight)) == 2, 'B3_LM_HEAD_ND_REQUIRED')
            if local:
                region = weight[local[0]:local[-1]+1]
                plan.append((index, region, torch.zeros_like(region), DenseRegionSnapshot))
            else:
                guards[site] = 'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'
            readers[weight.untyped_storage().data_ptr()] = index
        else:
            require(weight.dtype == torch.int8 and not weight.requires_grad, 'B3_WEIGHT_LAYOUT')
            replacement = (generic.transform(weight, generic.RECIPES[definition['name']], site=site)
                if handler == 'generic' else primitives.bit_flip_sign(weight)
                if handler == 'weight_sign' else primitives.weight_requant(weight))
            plan.append((index, weight, replacement, Snapshot))
            readers[weight.untyped_storage().data_ptr()] = index
    runtime.vocabulary_guards = guards
    if getattr(runtime,'acceptance_trace',None) is not None:
        from .weight_trace import prepare
        prepare(runtime,plan)
    # Allocation failures are still before any mutation. Enable's rollback owns
    # every allocated snapshot, including a partially prepared plan.
    for _, target, _, snapshot_type in plan:
        snapshot = snapshot_type(target, budget)
        budget -= snapshot.size
        runtime.snapshots.append(snapshot)
    runtime.weight_pointers.update(readers)
    runtime.vocabulary_guards = guards
    sites_by_index = {index: site for site, index in runtime.indices.items()}
    for ordinal,(index, target, replacement, _) in enumerate(plan):
        collector = getattr(runtime, 'effect_changes', None)
        if collector is not None:
            # Enable-time parameter mutation is not attributable to the last
            # baseline request. Record the complete selected region once.
            collector.observe(sites_by_index[index], target, replacement,
                              frame=None, request_ids=[], component='parameter')
        target.copy_(replacement)
        runtime.counts[index, 0].add_(1)
        if getattr(runtime,'acceptance_trace',None) is not None:
            runtime.acceptance_trace.applied(runtime.weight_trace_regions[ordinal][0])
