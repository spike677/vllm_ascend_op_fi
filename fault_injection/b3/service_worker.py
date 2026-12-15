"""Installed D032 bindings. No launch, source extraction or CLI-side fault code."""
import hashlib
import os
import secrets

from .service_projection import PROJECTIONS, PersistentOperands
from .quant_squeeze import Squeeze
from .quant_squeeze_v2 import SqueezeV2, require
from .quant_squeeze_v1 import SqueezeV1, index_projection
from .readonly_v2_rows import is_v2

from .service_profiles import Q4, V41, PROFILES, group_members

SITE = Q4.path.format(layer=Q4.layer)
from .service_catalogue import CONTRACTS

RECIPES = {**PROJECTIONS, **{n: Squeeze(c.mode, c.gain) for n, c in CONTRACTS.items()
                              if n not in PROJECTIONS}}


def software():
    """Verify executable package files against the installed wheel's RECORD."""
    from dcatpfi_tools.service_install import installed_files
    result = installed_files()
    require('fault_injection/b3/service_worker.py' in result['loaded'], 'SERVICE_NOT_INSTALLED')
    return result


def fingerprint(module):
    import torch
    def operand(t):
        data = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        require(len(data) == t.numel()*t.element_size(), 'D032_BYTES')
        return dict(shape=list(t.shape), dtype=str(t.dtype), nbytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest())
    return dict(weight=operand(module.weight), scale=operand(module.weight_scale))


def choose(runner):
    import torch
    import torch_npu
    config = runner.vllm_config
    pc = config.parallel_config
    require(config.model_config.enforce_eager and not getattr(pc, 'enable_dbo', False), 'D032_RUNNER_EAGER')
    world = pc.tensor_parallel_size
    require(world in (2, 8) and pc.data_parallel_size == pc.pipeline_parallel_size == 1,
            'D032_GROUP')
    require(not config.kv_transfer_config and not config.speculative_config and not config.lora_config,
            'D032_SPECIAL_PATH')
    cfg = config.model_config.hf_text_config
    if not is_v2(runner):
        require(pc.enable_expert_parallel, 'D032_V1_EP')
        name, module = index_projection(runner.model, cfg, torch_npu.get_npu_format)
        return name, module, SqueezeV1
    require(not pc.enable_expert_parallel, 'D032_Q4_EP')
    obj = runner.model.get_submodule(SITE)
    require(type(obj.quant_method.quant_method).__name__ == Q4.method, 'D032_METHOD')
    w, s = obj.weight, obj.weight_scale
    require(w.dtype == torch.int8 and torch_npu.get_npu_format(w) == Q4.storage_format and s.dtype == torch.bfloat16
            and torch.isfinite(s).all().item(), 'D032_DTYPE')
    heads = int(getattr(obj, 'total_num_heads', cfg.num_attention_heads))
    kv = int(getattr(obj, 'total_num_kv_heads', cfg.num_key_value_heads))
    dim = int(getattr(obj, 'head_size', getattr(cfg, 'head_dim', cfg.hidden_size//heads)))
    widths = [heads//world*dim, max(1, kv//world)*dim, max(1, kv//world)*dim]
    require(heads%world == 0 and (kv%world == 0 or world%kv == 0)
            and list(obj.output_partition_sizes) in (widths, [sum(widths)])
            and list(w.shape) == [cfg.hidden_size, sum(widths)] and cfg.hidden_size == Q4.hidden
            and (world != 2 or sum(widths) == Q4.tp2_width)
            and s.shape == (sum(widths),), 'D032_SEGMENTS')
    for t in (w, s):
        require(t.is_contiguous() and not t.requires_grad and not t.storage_offset()
                and t.untyped_storage().nbytes() == t.numel()*t.element_size(), 'D032_LAYOUT')
        require(sum(p.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                    for _, p in runner.model.named_parameters(remove_duplicate=False)) == 1, 'D032_ALIAS')
    return SITE, obj, SqueezeV2


class Binding:
    """One generation per service. Request completion alone never removes a binding."""
    def __init__(self, runner, target, adapter, ops, *, measure=False):
        self.runner, self.target, self.adapter, self.ops = runner, target, adapter, ops
        self.measure = measure
        self.before = fingerprint(target)
        self.live = self.key = None
        self.generation = 0

    def audit(self):
        require(self.live is None and self.key is None, 'D032_ACTIVE_BINDING')
        require(fingerprint(self.target) == self.before, 'D032_BYTES_CHANGED')
        return dict(bytes_verified=True, restored=True, idle_audit=True,
                    leases=0, bindings=0, owners=0, hooks=0, operands=self.before)

    def snapshot(self):
        if self.live is None:
            return dict(idle=True, pins=0)
        return self.live.report()

    def matches(self):
        return (self.live is not None and bool(self.live.pins)
                and all(getattr(o, n) is h for o, n, h, _, _ in self.live.pins)
                and self.live.module.weight is self.live.weight
                and self.live.module.weight_scale is self.live.scale)

    def step(self, stage, stamp, name):
        key = (stamp['service'], stamp['owner'], stamp['generation'], name)
        enable = stamp['action'] == 'enable'
        require(name in RECIPES, 'D032_RECIPE')
        if stage == 'drained':
            if enable:
                require(self.live is None and key[2] > self.generation, 'D032_STALE')
                self.audit()
            else:
                require(key == self.key and self.matches(), 'D032_WRONG_BINDING')
            return dict(ready=True)
        if stage == 'applied' and enable:
            require(self.live is None and key[2] > self.generation, 'D032_STALE')
            self.generation, self.key = key[2], key
            self.live = self.adapter(self.runner, self.target, self.ops, RECIPES[name], measure=self.measure)
            if self.live.spec.mode in ('weight','weight_scale'):
                # Register undo before the first write. Rollback uses this same path.
                self.live.persistent = PersistentOperands(self.target, self.live.spec.mode)
                self.live.persistent.install()
            self.live.attach()
            require(self.matches(), 'D032_PINS')
            return dict(binding_verified=True, armed=True)
        require((stage == 'applied' and not enable) or (stage == 'rolled_back' and enable),
                'D032_STATE')
        final = self.snapshot()
        if self.key is not None:
            require(self.key == key, 'D032_OWNER')
            if self.live is not None:
                self.live.detach()
                if self.live.persistent is not None:
                    self.live.persistent.restore()
                    final['physical_recovery'] = self.live.persistent.restored
                require(self.live.report()['idle'], 'D032_NOT_IDLE')
            self.key = self.live = None
        else:
            require(stage == 'rolled_back', 'D032_NOT_ACTIVE')
        return dict(final=final, **self.audit())


def resolve_sites(runner, profile, names):
    """Resolve only requested roles. Failures cannot block other families or service startup."""
    sites, roles = {}, {}
    for name in names:
        require(name in RECIPES, 'SERVICE_RECIPE')
        try:
            require(profile.trial, 'SERVICE_GROUP_DEVICE_UNVERIFIED')
            spec = RECIPES[name]
            if spec.mode == 'shared_int8':
                require(runner.vllm_config.scheduler_config.max_num_seqs >= 2, 'SERVICE_SINGLE_SEQUENCE')
            role = profile.model.role
            if role not in roles:
                path, _, adapter = choose(runner)
                roles[role] = dict(site=path, method=adapter.__name__)
            sites[name] = roles[role]
        except Exception as exc:
            sites[name] = dict(reason=type(exc).__name__ + ' ' + str(exc)[:220])
    return sites


class ServiceExtension:
    """Private collective RPC. Only the application controller builds transition stamps."""
    def dcat_service(self, stage, data):
        import torch
        import torch_npu
        from vllm.distributed.parallel_state import get_tp_group
        rank = int(self.rank)
        try:
            profile = PROFILES.get(os.environ.get('DCAT_SERVICE_PROFILE'))
            require(profile and not os.environ.get('VLLM_SERVER_DEV_MODE'), 'SERVICE_PROFILE')
            with torch.inference_mode():
                runner = self.model_runner
                config = runner.vllm_config
                pc = config.parallel_config
                require(profile.tp == pc.tensor_parallel_size and profile.ep == pc.enable_expert_parallel
                        and profile.model is (Q4 if is_v2(runner) else V41), 'SERVICE_RUNNER')
                group = group_members(get_tp_group(), rank, profile.tp)
                ep = None
                if pc.enable_expert_parallel:
                    from vllm.distributed.parallel_state import get_ep_group
                    ep = group_members(get_ep_group(), rank, profile.tp)
                    require(set(ep) == set(group), 'SERVICE_EP_GROUP')
                if not hasattr(self, '_dcat_service_identity'):
                    require(stage == 'identity', 'SERVICE_NOT_CONFIGURED')
                    self._dcat_measure = os.environ.get('DCAT_SERVICE_MEASURE') == 'isolated'
                    self._dcat_binding = None
                    self._dcat_tap = None
                    if self._dcat_measure and profile.model is Q4:
                        from .service_logits import LogitTap
                        self._dcat_tap = LogitTap(runner, rank)
                    native = os.environ.get('DCAT_SERVICE_ENABLED') == '1'
                    if native:
                        from dcatpfi_tools.service_native import plugin_ready
                        plugin_ready()
                    self._dcat_service_identity = dict(
                        plugin=native, measure=self._dcat_measure,
                        rank=rank, boot=secrets.token_hex(16), pid=os.getpid(), tp=group, ep=ep,
                        profile=os.environ['DCAT_SERVICE_PROFILE'], software=software(),
                        hardware=torch.npu.get_device_name(torch.npu.current_device()),
                        capacity=config.scheduler_config.max_num_seqs,
                        async_scheduling=config.scheduler_config.async_scheduling,
                        prefix=config.cache_config.enable_prefix_caching,
                        eager=config.model_config.enforce_eager)
                identity = self._dcat_service_identity
                binding = self._dcat_binding
                require(identity['tp'] == group and identity['ep'] == ep and
                        identity['profile'] == os.environ['DCAT_SERVICE_PROFILE'], 'SERVICE_GROUP_DRIFT')
                row = dict(rank=rank, ok=True, boot=identity['boot'])
                if stage == 'identity':
                    return dict(row, identity=identity)
                require(data['boots'][str(rank)] == identity['boot'], 'SERVICE_BOOT')
                if stage == 'resolve':
                    return dict(row, sites=resolve_sites(runner, profile, data['names']))
                if stage == 'status':
                    return dict(row, binding=binding.key if binding else None,
                                report=binding.snapshot() if binding else dict(idle=True, pins=0),
                                trace=self._dcat_tap.status() if self._dcat_tap else None)
                torch.npu.synchronize()
                require(getattr(runner, 'execute_model_state', None) is None and
                        (binding is None or not binding.live or
                         (binding.live.thread is None and binding.live.pending is None and
                          binding.live.frame is None)), 'SERVICE_READER')
                stamp = data['stamp']
                name = data['name']
                require(name in RECIPES and profile.trial, 'SERVICE_UNREVIEWED')
                if stage == 'drained' and stamp['action'] == 'enable':
                    site, module, adapter = choose(runner)
                    require(site == data['site'], 'SERVICE_TARGET_DRIFT')
                    if binding is None or binding.site != site:
                        if binding is not None:
                            binding.audit()
                        binding = Binding(runner, module, adapter, torch_npu, measure=self._dcat_measure)
                        binding.site = site
                        self._dcat_binding = binding
                if stage == 'no_write':
                    require(stamp['action'] == 'enable', 'SERVICE_NOT_ENABLING')
                    if binding is not None:
                        binding.audit()
                    changes = dict(no_write_proven=True, prior_state_intact=True)
                else:
                    require(binding is not None and runner.model.get_submodule(binding.site) is binding.target,
                            'SERVICE_TARGET_DRIFT')
                    changes = binding.step(stage, stamp, name)
                torch.npu.synchronize()
                return dict(row, **stamp, stage=stage, **changes, synchronized=True, active_readers=0,
                            pending_streams=0, pending_outputs=0, async_scheduling=identity['async_scheduling'],
                            local_cache_isolated=config.kv_transfer_config is None,
                            report=binding.snapshot() if binding else dict(idle=True, pins=0))
        except Exception as exc:
            return dict(rank=rank, ok=False, boot=getattr(self, '_dcat_service_identity', {}).get('boot'),
                        error=type(exc).__name__ + ' ' + str(exc)[:220])
