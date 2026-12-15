"""Installed D032 bindings. No launch, source extraction or CLI-side fault code."""
import hashlib
import importlib.metadata as md
import os
from pathlib import Path
import secrets

from .catalogue import LIBRARY
from .quant_squeeze import Squeeze
from .quant_squeeze_v2 import SqueezeV2, require
from .quant_squeeze_v1 import SqueezeV1, index_projection
from .readonly_v2_rows import is_v2

SITE = 'language_model.model.layers.3.self_attn.qkv_proj'
RECIPES = {
    'b3.row10.batch_scale_crowding': Squeeze('shared_int8', 1),
    'b3.row10.scale_overestimate': Squeeze('requant_scale', 64),
}


def software():
    """Verify executable package files against the installed wheel's RECORD."""
    import base64
    import sys
    dist = md.distribution('demoncatpfi')
    files = {}
    for item in dist.files or ():
        if item.parts[0] not in ('fault_injection', 'dcatpfi_tools') or item.suffix != '.py':
            continue
        path = Path(item.locate()).resolve()
        sha = hashlib.sha256(path.read_bytes())
        check = base64.urlsafe_b64encode(sha.digest()).decode().rstrip('=')
        require(item.hash and item.hash.mode == 'sha256' and item.hash.value == check, 'SERVICE_RECORD')
        files[item.as_posix()] = sha.hexdigest()
    root = Path(dist.locate_file('')).resolve()
    loaded = {}
    for key, mod in list(sys.modules.items()):
        if key.split('.')[0] in ('fault_injection', 'dcatpfi_tools') and getattr(mod, '__file__', None):
            path = Path(mod.__file__).resolve()
            relative = path.relative_to(root).as_posix()
            require(relative in files, 'SERVICE_SHADOW_IMPORT')
            loaded[relative] = files[relative]
    require('fault_injection/b3/service_worker.py' in loaded, 'SERVICE_NOT_INSTALLED')
    return dict(root=str(root), version=dist.version, loaded=loaded,
                sha256=hashlib.sha256(repr(sorted(files.items())).encode()).hexdigest())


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
    require(type(obj.quant_method.quant_method).__name__ == 'AscendW8A8DynamicLinearMethod', 'D032_METHOD')
    w, s = obj.weight, obj.weight_scale
    require(w.dtype == torch.int8 and torch_npu.get_npu_format(w) == 29 and s.dtype == torch.bfloat16
            and torch.isfinite(s).all().item(), 'D032_DTYPE')
    heads = int(getattr(obj, 'total_num_heads', cfg.num_attention_heads))
    kv = int(getattr(obj, 'total_num_kv_heads', cfg.num_key_value_heads))
    dim = int(getattr(obj, 'head_size', getattr(cfg, 'head_dim', cfg.hidden_size//heads)))
    widths = [heads//world*dim, max(1, kv//world)*dim, max(1, kv//world)*dim]
    require(heads%world == 0 and (kv%world == 0 or world%kv == 0)
            and list(obj.output_partition_sizes) in (widths, [sum(widths)])
            and list(w.shape) == [cfg.hidden_size, sum(widths)] and cfg.hidden_size == 2048
            and (world != 2 or sum(widths) == 4608)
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
                require(self.live.report()['idle'], 'D032_NOT_IDLE')
            self.key = self.live = None
        else:
            require(stage == 'rolled_back', 'D032_NOT_ACTIVE')
        return dict(final=final, **self.audit())


class ServiceExtension:
    """Private collective RPC. Only the application controller builds transition stamps."""
    def dcat_service(self, stage, data):
        import torch
        import torch_npu
        from vllm.distributed.parallel_state import get_tp_group
        rank = int(self.rank)
        try:
            require(os.environ.get('DCAT_SERVICE_PROFILE') in ('q4-tp2', 'v41-tp2-ep2', 'q4-tp8', 'v41-tp8-ep8')
                    and not os.environ.get('VLLM_SERVER_DEV_MODE'), 'SERVICE_PROFILE')
            with torch.inference_mode():
                runner = self.model_runner
                config = runner.vllm_config
                tp = get_tp_group()
                world = config.parallel_config.tensor_parallel_size
                group = list(range(world))
                require(list(tp.ranks) == group and int(tp.rank_in_group) == rank, 'SERVICE_GROUP')
                ep = None
                if config.parallel_config.enable_expert_parallel:
                    from vllm.distributed.parallel_state import get_ep_group
                    ep = list(get_ep_group().ranks)
                    require(ep == group and get_ep_group().rank_in_group == rank, 'SERVICE_EP_GROUP')
                if not hasattr(self, '_dcat_service_identity'):
                    require(stage == 'identity', 'SERVICE_NOT_CONFIGURED')
                    name, module, adapter = choose(runner)
                    expected = f'q4-tp{world}' if adapter is SqueezeV2 else f'v41-tp{world}-ep{world}'
                    require(os.environ['DCAT_SERVICE_PROFILE'] == expected,
                            'SERVICE_RUNNER')
                    inspect = os.environ.get('DCAT_SERVICE_MEASURE') == 'isolated'
                    self._dcat_binding = Binding(runner, module, adapter, torch_npu, measure=inspect)
                    self._dcat_tap = None
                    if inspect and adapter is SqueezeV2:
                        from .service_logits import LogitTap
                        self._dcat_tap = LogitTap(runner, rank)
                    self._dcat_service_identity = dict(
                        rank=rank, boot=secrets.token_hex(16), pid=os.getpid(), tp=list(tp.ranks), ep=ep,
                        site=name, software=software(), method=adapter.__name__,
                        hardware=torch.npu.get_device_name(torch.npu.current_device()),
                        capacity=config.scheduler_config.max_num_seqs,
                        async_scheduling=config.scheduler_config.async_scheduling,
                        prefix=config.cache_config.enable_prefix_caching,
                        eager=config.model_config.enforce_eager)
                identity = self._dcat_service_identity
                binding = self._dcat_binding
                require(runner.model.get_submodule(identity['site']) is binding.target, 'SERVICE_TARGET_DRIFT')
                row = dict(rank=rank, ok=True, boot=identity['boot'])
                if stage == 'identity':
                    return dict(row, identity=identity)
                require(data['boots'][rank] == identity['boot'], 'SERVICE_BOOT')
                if stage == 'status':
                    return dict(row, binding=binding.key, report=binding.snapshot(),
                                trace=self._dcat_tap.status() if self._dcat_tap else None)
                torch.npu.synchronize()
                require(getattr(runner, 'execute_model_state', None) is None and
                        (not binding.live or (binding.live.thread is None and binding.live.pending is None
                                              and binding.live.frame is None)), 'SERVICE_READER')
                stamp = data['stamp']
                changes = binding.step(stage, stamp, data['name'])
                torch.npu.synchronize()
                return dict(row, **stamp, stage=stage, **changes, synchronized=True, active_readers=0,
                            pending_streams=0, pending_outputs=0, async_scheduling=identity['async_scheduling'],
                            local_cache_isolated=config.kv_transfer_config is None, report=binding.snapshot())
        except Exception as exc:
            return dict(rank=rank, ok=False, boot=getattr(self, '_dcat_service_identity', {}).get('boot'),
                        error=type(exc).__name__ + ' ' + str(exc)[:220])
