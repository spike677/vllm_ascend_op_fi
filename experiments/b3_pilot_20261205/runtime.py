"""Five-case daily-mode Worker pilot. Hooks do no host tensor reads.

The launcher binds a private API, serializes traffic and disables prefix cache.
Persistent controls additionally drain and pause the scheduler. This deliberately
bounded pilot does not implement general concurrent page lifecycle management.
"""
import hashlib
import inspect
import json
import types
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from . import primitives
from .recipes import recipe
from .storage import Snapshot


def require(ok, code):
    if not ok:
        raise ValueError(code)


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensors(item)


def pointer(t):
    return t.untyped_storage().data_ptr()


class Consumption(TorchDispatchMode):
    def __init__(self, runtime):
        super().__init__()
        self.r = runtime

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        r = self.r
        kwargs = kwargs or {}
        used = {pointer(t) for t in tensors((args, kwargs))}
        pending = [(p, r.pending[p][0]) for p in used if p in r.pending]
        if any(ret.alias_info is not None for ret in func._schema.returns) or func._schema.name in ('aten::clone', 'aten::_to_copy'):
            pending = []
        result = func(*args, **kwargs)
        with _disable_current_modes():
            for p, index in pending:
                r.counts[index, 1].add_(1)
                del r.pending[p]
            name = func._schema.name
            if 'quant_matmul' in name:
                for p in used.intersection(r.weight_pointers):
                    r.counts[r.weight_pointers[p], 1].add_(1)
            if 'fused_infer_attention' in name or 'paged_attention' in name:
                for p in used.intersection(r.kv_pointers):
                    r.counts[r.kv_pointers[p], 1].add_(1)
            if name == 'vllm::triton_split_qkv_rmsnorm_mrope' and r.row == 18:
                require(len(r.parents) == 1, 'B3_FUSED_PARENT_UNPROVEN')
                require(isinstance(result, (tuple, list)) and len(result) == 4, 'B3_FUSED_LAYOUT')
                values = list(result)
                for pos, suffix in enumerate(('q_norm', 'k_norm')):
                    values[pos] = r.replace(r.parents[0] + '.fused.' + suffix, values[pos])
                result = tuple(values) if isinstance(result, tuple) else values
        return result


class Runtime:
    def __init__(self, worker, *, exchange=None):
        self.worker = worker
        self.runner = worker.model_runner
        self.model = self.runner.model
        self.rank = worker.rank
        self.exchange = exchange
        if exchange is None:
            from demoncat.runtime.vllm_ascend.worker_extension.persistent_worker_boundary import tp_exchange
            ranks, self.exchange = tp_exchange(worker)
            require(ranks == [0, 1], 'B3_PILOT_TP2_REQUIRED')
        self.owner = None
        self.generation = 0
        self.row = None
        self.recipe = None
        self.recipe_sha256 = None
        self.failure = None
        self.quarantined = False
        self.hooks = []
        self.method_pins = []
        self.snapshots = []
        self.targets = []
        self.parents = []
        self.pending = {}
        self.weight_pointers = {}
        self.kv_pointers = {}
        self.requests = []
        self.request_ids = []
        self.logits = {}
        self.measurement = False
        self.sequence = 0
        self.in_step = False
        self.modules = dict(self.model.named_modules())
        self._pin_control_boundaries()

    def fence(self):
        if next(self.model.parameters()).device.type == 'npu':
            torch.npu.current_stream().synchronize()

    def _pin(self, obj, name, fn, *, permanent=False):
        original = getattr(obj, name)
        existing = vars(obj).get(name)
        require(existing is None or (isinstance(existing, types.MethodType) and
                existing.__self__ is obj and existing.__func__ is getattr(type(obj), name)),
                'B3_FOREIGN_METHOD_WRAPPER:' + name)
        setattr(obj, name, fn)
        if not permanent:
            self.method_pins.append((obj, name, fn, existing))
        return original

    def _pin_control_boundaries(self):
        original = self.runner.execute_model

        def execute(scheduler, *args, **kwargs):
            # Fixed boundaries run on both ranks, including while quarantined.
            self.sequence += 1
            ids = list(scheduler.num_scheduled_tokens)
            rows = self.exchange(dict(rank=self.rank, sequence=self.sequence, ids=ids,
                                      quarantined=self.quarantined, owner=self.owner))
            if (any(r['quarantined'] for r in rows) or
                    any(r['sequence'] != self.sequence or r['ids'] != ids or r['owner'] != self.owner for r in rows)):
                self.quarantined = True
                raise RuntimeError('B3_RECOVERY_REQUIRED_WORKER_BLOCKED')
            self.request_ids = ids
            self.requests.extend(i for i in ids if i not in self.requests)
            self.in_step = True
            try:
                with Consumption(self):
                    value = original(scheduler, *args, **kwargs)
                if self.pending:
                    self.failure = self.failure or 'B3_CONSUMER_UNPROVEN'
                    self.pending.clear()
            except BaseException as exc:
                # No legal result to return: never replay an operator or fake output.
                self.quarantined = True
                self.failure = self.failure or type(exc).__name__ + ':' + str(exc)
                raise
            finally:
                self.in_step = False
            rows = self.exchange(dict(rank=self.rank, failure=self.failure, quarantined=self.quarantined))
            if any(r['quarantined'] for r in rows):
                self.quarantined = True
            if any(r['failure'] for r in rows):
                self.failure = self.failure or 'B3_PEER_FAILURE'
            return value

        self._pin(self.runner, 'execute_model', execute, permanent=True)
        logits_original = self.model.compute_logits

        def logits(*args, **kwargs):
            out = logits_original(*args, **kwargs)
            if out is not None and self.request_ids:
                # Collect device evidence; copy only when queried at a control boundary.
                if self.measurement or self.row in (None, 18, 23):
                    flags = torch.stack((torch.isnan(out).sum(), torch.isposinf(out).sum(), torch.isneginf(out).sum()))
                    for rid in self.request_ids:
                        entry = self.logits.setdefault(rid, [])
                        require(len(entry) < 32, 'B3_LOGITS_BUDGET')
                        entry.append(dict(flags=flags, full=out.detach().clone() if self.measurement else None))
            return out
        self._pin(self.model, 'compute_logits', logits, permanent=True)

    def _select(self, row):
        visual = getattr(self.model, 'visual', None)
        exclude = {id(m) for m in visual.modules()} if visual is not None else set()
        pairs = [(n, m) for n, m in self.modules.items() if id(m) not in exclude]
        if row == 18:
            ordinary = [(n, m) for n, m in pairs if type(m).__name__ in ('AscendGemmaRMSNorm', 'AscendRMSNorm')]
            fused = [(n, m) for n, m in pairs if all(hasattr(m, a) for a in ('q_norm', 'k_norm', 'qkv_proj', 'rotary_emb', 'attn'))]
            return ordinary, fused
        if row == 3:
            return [(n, m) for n, m in pairs if n.endswith('.mlp.act_fn')], []
        if row == 23:
            return [(n, m) for n, m in pairs if getattr(m, 'weight', None) is not None and
                    m.weight.dtype == torch.int8 and any(n.endswith(s) for s in
                    ('.qkv_proj', '.o_proj', '.gate_up_proj', '.down_proj', '.in_proj_qkvz', '.in_proj_ba', '.out_proj'))], []
        attention = [(n, m) for n, m in pairs if hasattr(m, 'impl') and
                     type(m.impl).__name__ == 'AscendAttentionBackendImpl']
        require(len(attention) == 16, 'B3_FULL_ATTENTION_CENSUS_REQUIRED')
        attention.sort(key=lambda p: int(p[0].split('.layers.')[1].split('.')[0]))
        chosen = attention[-2:]
        if row == 14:
            return chosen, []
        return [(n.rsplit('.attn', 1)[0] + '.o_proj', self.modules[n.rsplit('.attn', 1)[0] + '.o_proj']) for n, _ in chosen], []

    def inspect(self, name):
        definition, digest = recipe(name)
        pairs, fused = self._select(definition['row'])
        result = []
        for site, module in pairs + fused:
            fn = module.forward
            path = inspect.getsourcefile(fn)
            weight = getattr(module, 'weight', None)
            result.append(dict(name=site, type=type(module).__module__ + '.' + type(module).__qualname__,
                               forward_qualname=getattr(fn, '__qualname__', None), source_path=path,
                               source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None,
                               weight_shape=list(weight.shape) if weight is not None else None,
                               weight_dtype=str(weight.dtype) if weight is not None else None))
        return dict(rank=self.rank, recipe=definition, recipe_sha256=digest, targets=result,
                    fused_parent_count=len(fused), mutation=False)

    def replace(self, name, value):
        index = self.indices[name]
        fn = {18: primitives.norm_output, 3: primitives.activation_precision, 23: primitives.nonfinite_row}[self.row]
        with _disable_current_modes():
            result = fn(value)
            self.counts[index, 0].add_(1)
            self.pending[pointer(result)] = (index, result)
        return result

    def enable(self, name, owner, generation):
        require(not self.quarantined, 'B3_RECOVERY_REQUIRED')
        require(self.owner is None, 'B3_ALREADY_ENABLED')
        require(isinstance(owner, str) and owner and type(generation) is int and generation > self.generation,
                'B3_OWNER_GENERATION_REQUIRED')
        definition, digest = recipe(name)  # Only this recipe is resolved.
        pairs, fused = self._select(definition['row'])
        names = [n for n, _ in pairs] + [n + '.fused.' + s for n, _ in fused for s in ('q_norm', 'k_norm')]
        require(names and len(set(names)) == len(names), 'B3_TARGET_CENSUS')
        self.owner, self.generation = owner, generation
        self.recipe, self.recipe_sha256, self.row = definition, digest, definition['row']
        self.targets, self.indices = names, {n: i for i, n in enumerate(names)}
        self.counts = torch.zeros((len(names), 3), dtype=torch.int64, device=next(self.model.parameters()).device)
        self.requests, self.logits, self.failure = [], {}, None
        try:
            if self.row in (18, 3, 23):
                for name, module in pairs:
                    def post(mod, args, result, site=name):
                        value = result[0] if isinstance(result, tuple) else result
                        changed = self.replace(site, value)
                        return (changed,) + result[1:] if isinstance(result, tuple) else changed
                    self.hooks.append(module.register_forward_hook(post))
                for name, module in fused:
                    self.hooks.append(module.register_forward_pre_hook(lambda m, a, site=name: self.parents.append(site)))
                    self.hooks.append(module.register_forward_hook(lambda m, a, o: self.parents.pop() and None))
            elif self.row == 2:
                budget = 64 << 20
                for name, module in pairs:
                    t = module.weight
                    require(t.dtype == torch.int8 and not t.requires_grad, 'B3_WEIGHT_LAYOUT')
                    snapshot = Snapshot(t, budget)
                    budget -= snapshot.size
                    self.snapshots.append(snapshot)
                    t.copy_(primitives.weight_requant(t))
                    index = self.indices[name]
                    self.counts[index, 0].add_(1)
                    self.weight_pointers[pointer(t)] = index
            else:
                self._install_kv(pairs)
            self.fence()
        except BaseException:
            try:
                self.clean(owner, generation)
            except BaseException:
                self.quarantined = True
            raise
        return self.status()

    def _install_kv(self, pairs):
        budget = 64 << 20
        for name, module in pairs:
            impl = module.impl
            # Warm-up must initialize cache references before selected enable.
            t = impl.key_cache
            require(isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16,
                    'B3_KV_WARMUP_AND_BFLOAT16_REQUIRED')
            snapshot = Snapshot(t, budget)
            budget -= snapshot.size
            self.snapshots.append(snapshot)
            index = self.indices[name]
            self.kv_pointers[pointer(t)] = index
            for method, key_pos in (('reshape_and_cache', 1), ('do_kv_cache_update', 1)):
                original = getattr(impl, method)
                def writer(*args, _original=original, _index=index, _key_pos=key_pos, **kwargs):
                    values = list(args)
                    key = kwargs.get('key', values[_key_pos] if len(values) > _key_pos else None)
                    replacement, valid = primitives.key_integer_token_post(key)
                    self.counts[_index, 0].add_(valid.to(torch.int64))
                    self.counts[_index, 2].add_((~valid).to(torch.int64))
                    if 'key' in kwargs:
                        kwargs = dict(kwargs, key=replacement)
                    else:
                        values[_key_pos] = replacement
                    return _original(*values, **kwargs)
                self._pin(impl, method, writer)

    def clean(self, owner, generation):
        require(self.owner == owner and self.generation == generation, 'B3_OWNER_MISMATCH')
        require(not self.in_step, 'B3_INFLIGHT_MODEL_STEP')
        self.fence()
        for obj, name, wrapper, _ in self.method_pins:
            require(vars(obj).get(name) is wrapper, 'B3_WRAPPER_OWNER_CHANGED')
        proofs = [s.restore() for s in self.snapshots]
        for obj, name, wrapper, previous in reversed(self.method_pins):
            if previous is None:
                delattr(obj, name)
            else:
                setattr(obj, name, previous)
        for hook in self.hooks:
            hook.remove()
        self.fence()
        previous = self.status()
        self.method_pins.clear()
        self.hooks.clear()
        self.snapshots.clear()
        self.pending.clear()
        self.weight_pointers.clear()
        self.kv_pointers.clear()
        self.parents.clear()
        self.owner = None
        self.row = None
        return dict(rank=self.rank, restored=True, snapshots=proofs, final=previous,
                    audit=self.audit())

    def audit(self):
        return dict(rank=self.rank, owner=self.owner, active_hooks=len(self.hooks),
                    method_pins=len(self.method_pins), snapshots=len(self.snapshots),
                    pending=len(self.pending), recovery_required=self.quarantined)

    def status(self):
        counts = self.counts.cpu().tolist() if hasattr(self, 'counts') else []
        return dict(rank=self.rank, owner=self.owner, generation=self.generation,
                    recipe=self.recipe, recipe_sha256=self.recipe_sha256,
                    targets=[dict(name=n, applied=c[0], consumed=c[1], failed=c[2]) for n, c in zip(self.targets, counts)],
                    requests=list(self.requests), failure=self.failure, audit=self.audit(),
                    snapshot_bytes=sum(s.size for s in self.snapshots))

    def evidence(self, request_id=None):
        self.fence()
        result = {}
        for rid, steps in self.logits.items():
            if request_id is not None and not rid.startswith(request_id):
                continue
            rows = []
            for step in steps:
                row = dict(zip(('nan', 'posinf', 'neginf'), step['flags'].cpu().tolist()))
                if step['full'] is not None:
                    full = step['full'].float().cpu()
                    row['logits_sha256'] = hashlib.sha256(full.numpy().tobytes()).hexdigest()
                    # NLL uses the API's supplied, fixed next-token id; full raw
                    # logits stay on the Worker and are saved by a separate RPC.
                rows.append(row)
            result[rid] = rows
        return dict(rank=self.rank, requests=result, recipe_sha256=self.recipe_sha256)


class B3PilotExtension:
    def demoncat_b3(self, action, payload=None):
        import os
        require(os.environ.get('DCAT_B3_PILOT_AUTHORITY') == 'dedicated-development-only', 'B3_AUTHORITY_REQUIRED')
        payload = payload or {}
        if not hasattr(self, '_b3_pilot'):
            self._b3_pilot = Runtime(self)
        r = self._b3_pilot
        try:
            if action == 'enable':
                value = r.enable(payload['name'], payload['owner'], payload['generation'])
            elif action == 'clean':
                value = r.clean(payload['owner'], payload['generation'])
            elif action == 'rollback_if_owner':
                if r.owner is None:
                    value = dict(rank=r.rank, unchanged=True, recovery_required=r.quarantined)
                else:
                    value = r.clean(payload['owner'], payload['generation'])
            elif action == 'quarantine':
                r.quarantined = True
                r.failure = r.failure or payload['reason']
                value = r.audit()
            elif action == 'status':
                value = r.status()
            elif action == 'inspect':
                value = r.inspect(payload['name'])
            elif action == 'audit':
                value = r.audit()
            elif action == 'evidence':
                value = r.evidence(payload.get('request_id'))
            elif action == 'measurement':
                r.measurement = payload['enabled'] is True
                r.logits.clear()
                value = dict(rank=r.rank, measurement=r.measurement)
            else:
                raise ValueError('B3_UNKNOWN_CONTROL')
            return dict(ok=True, value=value, rank=self.rank)
        except Exception as exc:
            if action == 'clean':
                r.quarantined = True
            return dict(ok=False, code=str(exc), type=type(exc).__name__, rank=self.rank,
                        audit=r.audit())
