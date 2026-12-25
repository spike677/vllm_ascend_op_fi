"""Capture one live runner's sampling boundaries. Nothing is installed at discovery."""
import inspect

from ..effect_distribution import require

_MISSING = object()
_V2 = {'logits', 'expanded_idx_mapping', 'idx_mapping', 'idx_mapping_np',
       'pos', 'expanded_local_pos'}


class Boundary:
    """Bind the exact callable that will be wrapped, preserving instance overrides."""

    def __init__(self, owner, key, required=None, error='EFFECT_BOUNDARY'):
        self.owner, self.key = owner, key
        self.base = getattr(owner, key, None)
        require(callable(self.base) and hasattr(owner, '__dict__'), error)
        self.saved = vars(owner).get(key, _MISSING)
        if required is not None:
            try:
                self.signature = inspect.signature(self.base)
            except (TypeError, ValueError) as exc:
                raise ValueError(error) from exc
            require(required <= self.signature.parameters.keys(), error)

    def bind(self, *args, **kwargs):
        return self.signature.bind(*args, **kwargs)

    def original(self):
        return (vars(self.owner).get(self.key, _MISSING) is self.saved
                and getattr(self.owner, self.key, None) == self.base)

    def owns(self, wrapper):
        return getattr(self.owner, self.key, None) is wrapper

    def restore(self):
        if self.saved is _MISSING:
            delattr(self.owner, self.key)
        else:
            setattr(self.owner, self.key, self.saved)
        require(self.original(), 'EFFECT_RESTORE')


def worker_inputs(runner, cfg, finite):
    sampler = getattr(runner, 'sampler', None)
    require(callable(getattr(sampler, 'sample', None)) or
            (finite and callable(getattr(sampler, 'apply_sampling_params', None))),
            'EFFECT_NO_VISIBLE_SAMPLER')
    spec = getattr(cfg, 'speculative_config', None)
    require(not getattr(runner, 'is_pooling_model', False)
            and (spec is None or finite),
            'EFFECT_DECODING_MODE')
    require(getattr(cfg, 'watermark_config', None) is None
            and not getattr(runner, 'watermark_processor', None)
            and not getattr(sampler, 'watermark_processor', None), 'EFFECT_WATERMARK')
    tok = getattr(runner, 'tokenizer', None)
    if tok is None:
        from vllm.tokenizers.registry import cached_tokenizer_from_config
        tok = cached_tokenizer_from_config(cfg.model_config)
    return spec, tok


def reasoning_metadata(cfg, tokenizer):
    """Resolve optional public delimiters once. Never construct a parser."""
    reasoning = getattr(cfg, 'reasoning_config', None)
    structured = getattr(cfg, 'structured_outputs_config', None)
    parser = (getattr(reasoning, 'reasoning_parser', None) or
              getattr(structured, 'reasoning_parser', None) or '')

    def read(field):
        ids = getattr(reasoning, field, None)
        if isinstance(ids, (tuple, list)) and 0 < len(ids) <= 32 and all(
                type(i) is int and i >= 0 for i in ids):
            try:
                text = tokenizer.decode(list(ids), skip_special_tokens=False).strip()
                if text and '\ufffd' not in text:
                    return text
            except (TypeError, ValueError, KeyError, IndexError, UnicodeError, OverflowError):
                pass
        return ''

    # The forced end may include a whole transition sentence.
    start = read('natural_reasoning_start_token_ids') or read('reasoning_start_token_ids')
    end = read('natural_reasoning_end_token_ids')
    return start, end, parser if isinstance(parser, str) else ''


def _verification_mode(runner, spec, reject, sharder):
    """Check the live target verification contract, independently of the drafter."""
    mode = getattr(spec, 'rejection_sample_method', 'standard')
    block = getattr(reject, 'use_block_verification', False)
    rates = getattr(reject, 'synthetic_conditional_rates', None)
    adaptive = getattr(spec, 'enable_adaptive_verification', False)
    config = getattr(getattr(runner, 'ascend_config', None), 'rejection_sampler_config', None)
    require(mode in ('standard', 'block', 'synthetic') and block is (mode == 'block')
            and (rates is not None) == (mode == 'synthetic')
            and not getattr(spec, 'fly_window_size', None)
            and not getattr(reject, 'fly_window_size', 0)
            and getattr(reject, 'watermark_key', None) is None
            and getattr(runner.sampler, 'watermark_key', None) is None
            and not getattr(runner.sampler, 'use_fp64_gumbel', False)
            and not getattr(reject, 'use_fp64', False)
            and not (block and (getattr(config, 'enable_entropy_verify', False)
                                or getattr(reject, 'enable_entropy_verify', False)
                                or getattr(reject, 'use_entropy_verify', False)))
            and type(adaptive) is bool
            and getattr(reject, 'enable_adaptive_verification', False) is adaptive
            and getattr(sharder, 'adaptive_verification_enabled', adaptive) is adaptive
            and (adaptive or getattr(runner, 'adaptive_verification', None) is None),
            'EFFECT_DECODING_MODE')
    if rates is not None:
        import torch
        require(torch.is_tensor(rates) and rates.dtype == torch.float32
                and rates.shape == (spec.num_speculative_tokens,) and rates.is_contiguous()
                and bool((torch.isfinite(rates) & (rates >= 0) & (rates <= 1)).all()),
                'EFFECT_SYNTHETIC_RATES')
    return mode, adaptive


def _linear(spec, steps):
    """Optional topology metadata must describe one predecessor per depth."""
    tree = getattr(spec, 'speculative_token_tree', None)
    if tree is None:
        return True
    if isinstance(tree, str):
        import ast
        try:
            tree = ast.literal_eval(tree)
        except (ValueError, SyntaxError, RecursionError):
            return False
    return (isinstance(tree, (list, tuple)) and len(tree) == steps
            and all(isinstance(path, (list, tuple)) and len(path) == i
                    and all(type(x) is int and x == 0 for x in path)
                    for i, path in enumerate(tree, 1)))


class RuntimeBridge:
    """One activation's native objects and signatures. No hooks or scoring policy."""

    def __init__(self, runner, *, finite, spec):
        self.runner = runner
        self.sampler = sampler = getattr(runner, 'sampler', None)
        require(sampler is not None, 'EFFECT_NO_VISIBLE_SAMPLER')
        require(getattr(sampler, 'trace_replay_state', None) is None, 'EFFECT_REPLAY')
        # Linear verification can bypass sample entirely. Only require the
        # target processor in that case, never wrap the assistant sampler.
        self.target = bool(finite and hasattr(sampler, 'req_states')
                           and callable(getattr(runner, 'sample', None))
                           and callable(getattr(sampler, 'apply_sampling_params', None)))
        if self.target:
            self.score = Boundary(sampler, 'apply_sampling_params', _V2 | {'input_ids'},
                                  'EFFECT_TARGET_INTERFACE')
        else:
            self.score = Boundary(sampler, 'sample', set(), 'EFFECT_NO_VISIBLE_SAMPLER')
        names = self.score.signature.parameters.keys()
        self.kind = 'MRv2' if self.target or 'expanded_idx_mapping' in names else 'MRv1'
        if self.kind == 'MRv2':
            require(_V2 <= names and hasattr(sampler, 'req_states'), 'EFFECT_V2_INTERFACE')
            require(self.target or not finite, 'EFFECT_TARGET_INTERFACE')
            self.step = Boundary(runner, 'sample', {'input_batch'}, 'EFFECT_V2_INTERFACE')
            self.add = Boundary(sampler, 'add_request', {'req_idx', 'sampling_params'},
                                'EFFECT_REQUEST_INTERFACE')
        else:
            require({'logits', 'sampling_metadata'} <= names and hasattr(runner, 'input_batch'),
                    'EFFECT_SAMPLER_INTERFACE')
            self.step = Boundary(runner, '_sample', {'spec_decode_metadata'}, 'EFFECT_SAMPLER_INTERFACE')

        require(spec is None or self.target, 'EFFECT_DECODING_MODE')
        self.sharder = getattr(runner, 'batch_sharder', None)
        self.adaptive = False
        self.steps = self._steps(spec)
        if self.target and self.sharder is not None:
            self.shard = Boundary(self.sharder, 'shard_sampler_inputs')
        if self.steps:
            method = getattr(spec, 'method', None)
            self.draft_method = method if isinstance(method, str) else None
            self.verify = Boundary(self.reject, '_verify', _V2 | {
                'draft_logits', 'draft_sampled', 'cu_num_logits'}, 'EFFECT_VERIFY_INTERFACE')

    def _steps(self, spec):
        runner, sampler = self.runner, self.sampler
        steps = getattr(runner, 'num_speculative_steps', 0)
        width = getattr(runner, 'decode_query_len', 1)
        self.assistant = assistant = getattr(runner, 'speculator', None)
        if spec is None:
            require(not steps and width == 1 and assistant is None,
                    'EFFECT_DECODING_MODE')
            return 0
        self.reject = reject = getattr(runner, 'rejection_sampler', None)
        sharder = self.sharder
        require(type(steps) is int and steps > 0 and type(width) is int and steps + 1 == width
                and type(getattr(spec, 'num_speculative_tokens', None)) is int
                and spec.num_speculative_tokens == steps and assistant is not None
                and getattr(getattr(runner, 'model_state', None), 'num_new_sampled_tokens_per_step', None) == 1
                and callable(reject) and getattr(reject, 'sampler', None) is sampler
                and getattr(reject, 'num_speculative_steps', None) == steps, 'EFFECT_DECODING_MODE')
        self.mode, self.adaptive = _verification_mode(runner, spec, reject, sharder)
        require(_linear(spec, steps), 'EFFECT_NONLINEAR_DRAFT')
        self.draft_cache = cache = getattr(assistant, 'draft_logits', None)
        self.mapped = getattr(cache, 'row_mapping', None) is not None
        if self.mapped:
            # Only the non-Ascend, owner-aware cache implements this layout.
            require(not hasattr(runner, 'ascend_config')
                    and not type(runner).__module__.startswith('vllm_ascend.')
                    and str(getattr(runner, 'device', '')).split(':',1)[0] != 'npu'
                    and getattr(sharder, 'draft_logits', None) is cache
                    and callable(getattr(cache, 'owners_of', None))
                    and getattr(cache, 'inverse_row_mapping', None) is not None
                    and 0 <= getattr(sharder, 'tp_rank', -1) < getattr(sharder, 'tp_size', 0),
                    'EFFECT_DRAFT_CACHE_LAYOUT')
        return steps

    def nan_boundaries(self):
        """The native NaN diagnostic uses a callable and, on MRv1, a later handoff."""
        require(vars(self.runner).get('sampler') is self.sampler and callable(self.sampler),
                'EFFECT_NAN_CALLABLE')
        require(not getattr(self.sampler, 'return_sampling_mask', False), 'EFFECT_NAN_SAMPLING_MASK')
        book = None
        if self.kind == 'MRv1':
            book = Boundary(self.runner, '_bookkeeping_sync', {
                'sampler_output', 'logits', 'spec_decode_metadata'}, 'EFFECT_NAN_BOOKKEEPING')
        else:
            require(callable(getattr(self.sampler, 'get_logprobs_dims', None)), 'EFFECT_NAN_SAMPLER')
        return Boundary(self.runner, 'sampler'), book

    @property
    def input_batch(self):
        return self.runner.input_batch

    @property
    def requests(self):
        return self.runner.requests

    @property
    def req_states(self):
        return self.sampler.req_states

    @property
    def sampling_states(self):
        return getattr(self.sampler, 'sampling_states', None)

    def same(self, active_sampler):
        r = self.runner
        return (getattr(r, 'sampler', None) is active_sampler
                and (not self.target or getattr(r, 'batch_sharder', None) is self.sharder)
                and (not self.steps or (
                    getattr(r, 'rejection_sampler', None) is self.reject
                    and getattr(self.reject, 'sampler', None) is self.sampler
                    and getattr(r, 'speculator', None) is self.assistant
                    and getattr(self.assistant, 'draft_logits', None) is self.draft_cache
                    and (getattr(self.draft_cache, 'row_mapping', None) is not None) == self.mapped)))
