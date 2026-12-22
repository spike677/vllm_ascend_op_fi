"""Worker Extension for a user-owned, isolated vLLM development instance."""
import hashlib
import json
import logging
import os
import re
import secrets
import threading

from .effect_distribution import LEXICON, NAMES, NAN, require
from .effect_sampling import Sampling

_LOCK = threading.RLock()
PROTOCOL = 'dcat.effect.1'


def _topology(config):
    from vllm.distributed.parallel_state import get_dp_group, get_tp_group, get_world_group
    world, tp, dp = get_world_group(), get_tp_group(), get_dp_group()
    pc = config.parallel_config
    require(pc.pipeline_parallel_size == 1 and not getattr(pc, 'enable_dbo', False)
            and not getattr(pc, 'data_parallel_external_lb', False)
            and not getattr(pc, 'data_parallel_hybrid_lb', False)
            and not getattr(pc, 'enable_elastic_ep', False), 'EFFECT_PARALLEL')
    rank = world.rank
    width, replicas = pc.tensor_parallel_size, pc.data_parallel_size
    for g, size in ((tp, width), (dp, replicas), (world, width * replicas)):
        require(g.rank == rank and g.world_size == size == len(g.ranks) == len(set(g.ranks))
                and 0 <= g.rank_in_group < size and g.ranks[g.rank_in_group] == rank,
                'EFFECT_MEMBERS')
    require(set(tp.ranks).intersection(dp.ranks) == {rank}
            and set(tp.ranks).union(dp.ranks) <= set(world.ranks)
            and dp.rank_in_group == pc.data_parallel_rank, 'EFFECT_MEMBERS')
    return dict(rank=rank, engine=dp.rank_in_group, tp=list(tp.ranks), dp=list(dp.ranks),
                world=list(world.ranks))


def _create(worker, name, level, cache):
    cfg, runner = worker.vllm_config, worker.model_runner
    model = cfg.model_config
    require(callable(getattr(getattr(runner,'sampler',None),'sample',None)),
            'EFFECT_NO_VISIBLE_SAMPLER')
    require(getattr(cfg, 'speculative_config', None) is None
            and not getattr(runner, 'speculator', None)
            and not getattr(runner, 'is_pooling_model', False), 'EFFECT_DECODING_MODE')
    require(getattr(cfg, 'watermark_config', None) is None
            and not getattr(runner, 'watermark_processor', None)
            and not getattr(runner.sampler, 'watermark_processor', None), 'EFFECT_WATERMARK')
    tok = getattr(runner, 'tokenizer', None)
    if tok is None:
        from vllm.tokenizers.registry import cached_tokenizer_from_config
        tok = cached_tokenizer_from_config(model)
    eos = getattr(model.hf_text_config, 'eos_token_id', None)
    if type(eos) is int:
        eos = [eos]
    if name==NAMES[3]:
        ids=set(eos or ())
        # Read the loaded model's optional generation defaults once per
        # activation, never fetch a generation config on a decode step.
        read=getattr(model,'try_get_generation_config',None)
        settings=read() if callable(read) else {}
        for source in (settings or {},getattr(model,'override_generation_config',None) or {}):
            extra=source.get('eos_token_id')
            if extra is not None:
                ids.update([extra] if type(extra) is int else extra)
        require(all(type(i) is int and i>=0 for i in ids),'EFFECT_EOS')
        eos=sorted(ids)
    if name==NAN:
        from .effect_nan import NanSampling
        require(os.environ.get('VLLM_COMPUTE_NANS_IN_LOGITS')=='1','EFFECT_NAN_STATS_DISABLED')
        return NanSampling(runner,tok,model.get_vocab_size(),eos or (),model.seed or 0,name,level)
    return Sampling(runner, tok, model.get_vocab_size(), eos or (), model.seed or 0, name, level, cache)


class _State:
    def __init__(self, groups):
        self.boot = secrets.token_hex(16)
        self.groups = groups
        self.pool_cache = {}
        self.key = None
        self.phase = 'idle'
        self.diagnostic = None
        self.hook = None
        self.last = {}

    def report(self):
        if not self.hook:
            return self.last
        h = self.hook
        with h.lock:
            visibility = ('observed' if h.counts['calls'] else
                          'no_sample_call' if h.counts['no_sample_call'] else 'unverified')
            return dict(runner=h.kind, vocab=h.algorithm.width, pending=h.pending,
                        sample_boundary=visibility,
                        rare_candidates=len(h.algorithm.rare), lexicon=LEXICON, pool=h.algorithm.pool,
                        score_cap=h.algorithm.cap, spread_gain=h.algorithm.gain,
                        eos_guard=getattr(h.algorithm,'eos',()) if h.guard else None,
                        counters=dict(h.counts), sampling_error=h.reason,
                        attached=h.bound())

    def perform(self, worker, action, key):
        if action == 'query':
            if self.phase == 'active':
                require(self.hook.bound() and self.hook.runner is worker.model_runner,
                        'EFFECT_BINDING_DRIFT')
                require(not self.hook.reason, self.hook.reason)
            require(self.phase not in ('uncertain','refused'), 'EFFECT_CLEAN_REQUIRED')
            return
        nonce, name, level = key
        if action == 'prepare' and self.key != key:
            require(self.phase in ('idle', 'clean'), 'EFFECT_BUSY')
            require(not self.key or self.key[0] < nonce, 'EFFECT_STALE')
            # Record the attempt even on refusal so a matching clean is safe.
            self.key, self.phase, self.last = key, 'refused', {}
            require(self.diagnostic is None or self.diagnostic==(name==NAN),
                    'EFFECT_DIAGNOSTIC_SEPARATE_INSTANCE')
            self.hook = _create(worker, name, level, self.pool_cache)
            self.diagnostic = name==NAN
            self.phase = 'ready'
            return
        require(self.key == key, 'EFFECT_GENERATION')
        if action == 'clean':
            if self.hook is not None:
                require(self.hook.runner is worker.model_runner, 'EFFECT_BINDING_DRIFT')
                if self.phase in ('active', 'uncertain'):
                    self.hook.detach()
                self.last = self.report()
                self.hook = None
            self.phase = 'clean'
            return
        require(self.phase in ('ready', 'active'), 'EFFECT_NOT_PREPARED')
        require(self.hook.runner is worker.model_runner, 'EFFECT_BINDING_DRIFT')
        if self.phase == 'active':
            require(self.hook.bound() and not self.hook.reason, 'EFFECT_BINDING_DRIFT')
        elif action == 'inject':
            self.phase = 'uncertain'
            self.hook.attach()
            self.phase = 'active'


def _control(worker, msg):
    require(os.environ.get('VLLM_SERVER_DEV_MODE') == '1'
            and not any(os.environ.get(k) for k in (
                'DCAT_SERVICE_ENABLED', 'DCAT_SERVICE_SOCKET', 'DCAT_DEDICATED_DP',
                'DCAT_DEDICATED_TASK')), 'EFFECT_ISOLATED_INSTANCE_ONLY')
    require(type(msg) is dict and msg.get('protocol') == PROTOCOL, 'EFFECT_PROTOCOL')
    action = msg['action']
    alias = msg['model']
    served = worker.vllm_config.model_config.served_model_name
    require(isinstance(alias, str) and alias and
            (alias == served or isinstance(served, list) and alias in served), 'EFFECT_ALIAS')
    key = None
    fields = {'protocol','action','model','receipt'}
    require(re.fullmatch('[0-9a-f]{32}',msg['receipt']), 'EFFECT_RECEIPT')
    if action != 'query':
        fields.update(('generation','effect','level'))
        require(action in ('prepare','inject','clean') and msg['effect'] in (*NAMES,NAN)
                and msg['level'] in ('low','medium','high')
                and re.fullmatch('[0-9a-f]{32}',msg['generation']), 'EFFECT_OPERATION')
        key = msg['generation'], msg['effect'], msg['level']
    require(set(msg) == fields, 'EFFECT_FIELDS')
    groups = _topology(worker.vllm_config)
    state = getattr(worker, '_dcat_effect_state', None)
    if state is None:
        state = worker._dcat_effect_state = _State(groups)
    require(state.groups == groups, 'EFFECT_TOPOLOGY_DRIFT')
    reason = None
    try:
        state.perform(worker, action, key)
    except Exception as exc:
        reason = _reason(exc)
    generation, effect, level = state.key or (None,None,None)
    return dict(protocol=PROTOCOL, action=action, model=alias, receipt=msg['receipt'], ok=reason is None,
                reason=reason, boot=state.boot, phase=state.phase, generation=generation,
                effect=effect, level=level, **groups, **state.report())


def _reason(exc):
    text = str(exc)
    return text if re.fullmatch('EFFECT_[A-Z0-9_]+',text) else type(exc).__name__


class EffectWorker:
    """Separate from DedicatedWorker. Exactly one fixed RPC method."""
    def dcat_effect(self, payload):
        with _LOCK:
            try:
                require(isinstance(payload, str) and len(payload) <= 8192, 'EFFECT_PAYLOAD')
                result = _control(self, json.loads(payload))
            except Exception as exc:
                return dict(protocol=PROTOCOL, ok=False, reason=_reason(exc))
            # The internal load balancer can discard every reply except DP0.
            # One line per control operation, never per forward or per token.
            try:
                audit = result.copy()
                audit['model_sha256'] = hashlib.sha256(audit.pop('model').encode()).hexdigest()
                logging.getLogger('vllm.dcat.effects').info(
                    'DCAT_EFFECT_RECEIPT %s', json.dumps(audit,separators=(',',':')))
            except Exception:
                # Logging is observational. Missing evidence cannot confirm a group.
                result['log_unavailable'] = True
            return result
