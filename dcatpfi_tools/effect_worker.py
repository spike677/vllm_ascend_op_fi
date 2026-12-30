"""Effect RPC implementation for both supported native control paths."""
import hashlib
import json
import logging
import os
import re
import secrets
from demoncat.runtime.vllm_ascend.worker_extension import DemonCATWorkerExtension as EffectWorker

from .effect_distribution import LEXICON, FINITE, NAN, require
from .effect_sampling import Sampling
from .effects.runtime import reasoning_metadata, worker_inputs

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


def _speculative_nan(model):
    """A client RPC cannot opt an unpatched verifier into diagnostic NaNs."""
    from pathlib import Path
    from .effect_client import _CONFIG, _load
    try:
        path = Path.home() / _CONFIG
    except RuntimeError:
        return False
    if not path.is_file() or path.is_symlink():
        return False
    policy = {}
    target, _ = _load(path, policy=policy)
    aliases = model.served_model_name
    return policy['allow_speculative_nan'] and target['model'] in (
        [aliases] if isinstance(aliases, str) else aliases)


def _create(worker, name, level, cache, scope):
    cfg, runner = worker.vllm_config, worker.model_runner
    model = cfg.model_config
    speculative = name == NAN and getattr(cfg, 'speculative_config', None) is not None
    if speculative:
        require(_speculative_nan(model), 'EFFECT_DECODING_MODE')
    spec, tok = worker_inputs(runner, cfg, name in FINITE or speculative)
    eos = getattr(model.hf_text_config, 'eos_token_id', None)
    if type(eos) is int:
        eos = [eos]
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
        require(scope=='generation','EFFECT_SCOPE')
        from .effect_nan import NanSampling, SpeculativeNan
        if not speculative:
            return NanSampling(runner,tok,model.get_vocab_size(),eos or (),model.seed or 0,name,level)
        hook=SpeculativeNan(runner,tok,model.get_vocab_size(),eos or (),model.seed or 0,name,level,spec=spec)
    else:
        metadata=reasoning_metadata(cfg,tok) if scope!='generation' else None
        hook=Sampling(runner,tok,model.get_vocab_size(),eos or (),model.seed or 0,name,level,cache,
                      spec=spec,scope=scope,reasoning=metadata)
    config=getattr(cfg,'kv_transfer_config',None)
    if hook.target and config is not None:
        from .effect_transfer import Transfers
        hook.transfer=Transfers(hook,config)
    return hook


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
                        sample_boundary=visibility, stopped=h.stopped,
                        **({'transfer':h.transfer.report()} if h.transfer else {}),
                        rare_candidates=len(h.algorithm.rare), lexicon=LEXICON, pool=h.algorithm.pool,
                        score_cap=h.algorithm.cap, spread_gain=h.algorithm.gain,
                        eos_guard=h.algorithm.eos, sampling=h.sampling_report(),
                        **({'nan_observation':h.observation()} if self.diagnostic else {}),
                        counters=dict(h.counts), sampling_error=h.reason,
                        attached=h.bound())

    def cancel_missing(self, key, previous, rank):
        """Close a never-received prepare only against its exact pre-prepare state."""
        require(self.hook is None and self.phase in ('idle','clean')
                and previous['boots'].get(str(rank))==self.boot
                and previous['phase']==self.phase
                and previous['key']==(list(self.key) if self.key else None)
                and (not self.key or self.key[0]<key[0]), 'EFFECT_GENERATION')
        # A delayed prepare/inject for this nonce can never re-arm the sampler.
        self.key, self.phase = key, 'clean'
        self.last = dict(attached=False, pending=0, stopped=True, prepare_not_received=True)

    def perform(self, worker, action, key):
        if action == 'query':
            if self.phase == 'active':
                require(self.hook.bound() and self.hook.runner is worker.model_runner,
                        'EFFECT_BINDING_DRIFT')
                require(not self.hook.reason, self.hook.reason)
            require(self.phase not in ('uncertain','refused'), 'EFFECT_CLEAN_REQUIRED')
            return
        nonce, name, level, scope = key
        if action=='preflight' or (action=='prepare' and self.key!=key):
            require(self.phase in ('idle','clean') and self.hook is None, 'EFFECT_BUSY')
            require(not self.key or self.key[0] < nonce, 'EFFECT_STALE')
            require(not self.last.get('attached') and not self.last.get('pending')
                    and not self.last.get('transfer', {}).get('pending'), 'EFFECT_CLEAN_REQUIRED')
            # Construction binds no wrappers. Publish the new generation,
            # including the vocabulary cache, only after every check passes.
            cache = self.pool_cache.copy()
            hook = _create(worker, name, level, cache, scope)
            if action=='prepare':
                self.key, self.phase, self.last = key, 'ready', {}
                self.pool_cache, self.hook, self.diagnostic = cache, hook, name==NAN
            return
        require(self.key == key, 'EFFECT_GENERATION')
        if action == 'quiesce':
            if self.phase=='clean':
                return
            if self.hook is not None:
                with self.hook.lock:
                    self.hook.stopped=True
                    self.phase='stopping'
                    require(self.hook.runner is worker.model_runner,'EFFECT_BINDING_DRIFT')
                    require(not self.hook.hooks or self.hook.bound(),'EFFECT_OWNER')
            else:
                self.phase='stopping'
            return
        if action == 'clean':
            if self.hook is not None:
                require(self.hook.runner is worker.model_runner, 'EFFECT_BINDING_DRIFT')
                require(not self.hook.target or not self.hook.hooks or
                        self.phase=='stopping' and self.hook.stopped,'EFFECT_FENCE_REQUIRED')
                if self.phase in ('active','uncertain','stopping') and self.hook.hooks:
                    self.hook.detach()
                self.last = self.report()
                self.hook = None
            elif not self.last:
                # Prepare was declined before installing any wrappers.
                self.last=dict(attached=False,pending=0,stopped=True)
            self.diagnostic = None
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


def validate_message(msg, served):
    require(type(msg) is dict and msg.get('protocol') == PROTOCOL, 'EFFECT_PROTOCOL')
    action = msg['action']
    alias = msg['model']
    require(isinstance(alias, str) and alias and
            (alias == served or isinstance(served, list) and alias in served), 'EFFECT_ALIAS')
    key = None
    fields = {'protocol','action','model','receipt'}
    require(re.fullmatch('[0-9a-f]{32}',msg['receipt']), 'EFFECT_RECEIPT')
    if action != 'query':
        fields.update(('generation','effect','level'))
        require(action in ('preflight','prepare','inject','quiesce','clean') and msg['effect'] in (*FINITE,NAN)
                and msg['level'] in ('low','medium','high')
                and re.fullmatch('[0-9a-f]{32}',msg['generation']), 'EFFECT_OPERATION')
        if 'scope' in msg:
            fields.add('scope')
        scope=msg.get('scope','generation')
        require(scope in ('generation','body','auto'),'EFFECT_SCOPE')
        key = msg['generation'], msg['effect'], msg['level'], scope
    if action=='clean' and 'cancel_missing' in msg:
        fields.add('cancel_missing')
    require(set(msg) == fields, 'EFFECT_FIELDS')
    return action, key


def _http_groups(config, groups):
    # Non-elastic ParallelConfig snapshots the exact launch DP count before
    # reconfigure_for_independent_dp_rank resets the Dense executor to DP1.
    # A hidden EngineCore must still participate in receipt reconciliation.
    pc = getattr(config, 'parallel_config', None)
    if (getattr(pc, 'data_parallel_size', None) != 1 or
            getattr(config.model_config, 'is_moe', None) is not False or
            not callable(getattr(pc, 'reconfigure_for_independent_dp_rank', None))):
        return groups
    count = getattr(pc, 'elastic_ep_max_dp_size', None)
    index = getattr(pc, 'data_parallel_index', None)
    require(getattr(pc, 'enable_elastic_ep', None) is False and
            type(count) is int and count >= 1 and type(index) is int and
            0 <= index < count, 'EFFECT_INDEPENDENT_DP')
    if count == 1:
        return groups
    from .service_replicas import control_groups
    projected = control_groups(config, groups, count)
    return {k:projected[k] for k in groups}


def _control(worker, msg):
    from .effects.control import local_authority, check_precision_idle
    boot = None
    # A dedicated worker always requires the controller's per-request
    # grant, including when the framework's HTTP dev API is enabled.
    if os.environ.get('VLLM_SERVER_DEV_MODE') == '1' and not getattr(worker, '_dcat_service_identity', None):
        require(not getattr(worker, '_dcat_service_identity', None)
                and not any(os.environ.get(k) for k in (
                    'DCAT_SERVICE_ENABLED', 'DCAT_SERVICE_SOCKET', 'DCAT_DEDICATED_DP',
                    'DCAT_DEDICATED_TASK')), 'EFFECT_ISOLATED_INSTANCE_ONLY')
    else:
        boot = local_authority(worker, msg)
    alias = msg['model']
    action, key = validate_message(msg, worker.vllm_config.model_config.served_model_name)
    if action in ('preflight','prepare','inject'):
        check_precision_idle(worker)
    groups = _topology(worker.vllm_config)
    if boot is None:
        groups = _http_groups(worker.vllm_config, groups)
    else:
        census = worker._dcat_service_identity.get('replica', {})
        if 'physical' in census:
            from .service_replicas import control_groups
            projected = control_groups(worker.vllm_config, groups, len(census['dp']))
            require(all(census.get(k) == v for k,v in projected.items()), 'EFFECT_TOPOLOGY_DRIFT')
            groups = {k:projected[k] for k in groups}
    state = getattr(worker, '_dcat_effect_state', None)
    if state is None:
        state = worker._dcat_effect_state = _State(groups)
    require(state.groups == groups, 'EFFECT_TOPOLOGY_DRIFT')
    reason = None
    try:
        if 'cancel_missing' in msg and state.key!=key:
            state.cancel_missing(key, msg['cancel_missing'], groups['rank'])
        else:
            state.perform(worker, action, key)
    except Exception as exc:
        reason = _reason(exc)
    generation, effect, level, scope = state.key or (None,None,None,None)
    return dict(protocol=PROTOCOL, action=action, model=alias, receipt=msg['receipt'], ok=reason is None,
                reason=reason, boot=state.boot, phase=state.phase, generation=generation,
                cancel_missing_supported=True, preflight_supported=True,
                **({'precision_boot': boot} if boot else {}),
                **({'checked':list(key)} if action=='preflight' else {}),
                effect=effect, level=level, scope=scope, **groups, **state.report())


def _reason(exc):
    text = str(exc)
    return text if re.fullmatch('EFFECT_[A-Z0-9_]+|RESTART_REQUIRED',text) else type(exc).__name__


def dcat_effect(self, payload):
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
