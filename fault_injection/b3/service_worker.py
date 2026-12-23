"""Installed D032 bindings. No launch, source extraction or CLI-side fault code."""
import hashlib
import os
import secrets

from .service_projection import PROJECTIONS, PersistentOperands
from . import service_qsa_input
from .quant_squeeze import Squeeze
from .quant_squeeze_v2 import SqueezeV2, require
from .quant_squeeze_v1 import SqueezeV1, index_projection
from importlib import metadata
from .service_admission import identify, deployment, ownership, runner_api, location_identity, permit

from .service_profiles import Q4, V41, PROFILES, group_members

SITE = Q4.path.format(layer=Q4.layer)
from .service_catalogue import CONTRACTS, PROJECTION, ALIAS, MAIN_CACHE, MLP, ROUTING, OVERFLOW, GATE, VOCAB, ORDER, NONFINITE, SAMPLING, RANGE, DESTINATION, KEY_MASS, PATCH, TP_SUM

RECIPES = {n: (c if c.role != PROJECTION else
               PROJECTIONS[n] if n in PROJECTIONS else Squeeze(c.mode, c.gain))
           for n,c in CONTRACTS.items()}


def software():
    """Verify executable package files against the installed wheel's RECORD."""
    from dcatpfi_tools.service_install import installed_files
    result = installed_files()
    require('fault_injection/b3/service_worker.py' in result['loaded'], 'SERVICE_NOT_INSTALLED')
    return result


def worker_identity(runner, rank, group, ep, native, measure):
    import torch
    config = runner.vllm_config
    return dict(
        plugin=native, measure=measure, runtime=deployment(runner),
        versions={k:metadata.version(k) for k in ('vllm','vllm-ascend','torch','torch-npu')},
        rank=rank, boot=secrets.token_hex(16), pid=os.getpid(), tp=group, ep=ep,
        profile=os.environ['DCAT_SERVICE_PROFILE'], software=software(),
        hardware=torch.npu.get_device_name(torch.npu.current_device()),
        capacity=config.scheduler_config.max_num_seqs,
        async_scheduling=config.scheduler_config.async_scheduling,
        prefix=config.cache_config.enable_prefix_caching,
        eager=config.model_config.enforce_eager)


def fingerprint(module):
    import torch
    def operand(t):
        data = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        require(len(data) == t.numel()*t.element_size(), 'D032_BYTES')
        return dict(shape=list(t.shape), dtype=str(t.dtype), nbytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest())
    return dict(weight=operand(module.weight), scale=operand(module.weight_scale))


def choose(runner):
    """Resolve the model role independently of the runner scheduler ABI."""
    import torch
    import torch_npu
    config = runner.vllm_config
    pc = config.parallel_config
    world = pc.tensor_parallel_size
    require(type(world) is int and world > 0, 'D032_GROUP')
    cfg = config.model_config.hf_text_config
    role = identify(runner)
    api = runner_api(runner)
    require(role is not None, 'SERVICE_MODEL_UNKNOWN')
    if role is V41:
        name, module = index_projection(runner.model, cfg, torch_npu.get_npu_format)
        return name, module, SqueezeV1 if api == 'v1' else None
    obj = runner.model.get_submodule(SITE)
    scheme = obj.quant_method.quant_method
    require(type(scheme).__name__ == Q4.method and scheme.act_quant_type == torch.int8
            and not getattr(obj, '_fused_preprocess_managed', False)
            and getattr(obj, 'bias', None) is None, 'D032_METHOD')
    w, s = obj.weight, obj.weight_scale
    require(w.dtype == torch.int8 and torch_npu.get_npu_format(w) == Q4.storage_format
            and s.dtype == torch.bfloat16 and w.device == s.device
            and torch.isfinite(s).all().item(), 'D032_DTYPE')
    heads, kv, dim = obj.total_num_heads, obj.total_num_kv_heads, obj.head_size
    widths = [heads//world*dim, max(1, kv//world)*dim, max(1, kv//world)*dim]
    require(heads%world == 0 and (kv%world == 0 or world%kv == 0)
            and list(obj.output_partition_sizes) in (widths, [sum(widths)])
            and list(w.shape) == [cfg.hidden_size, sum(widths)] and cfg.hidden_size == Q4.hidden
            and s.shape == (sum(widths),), 'D032_SEGMENTS')
    for t in (w, s):
        require(t.is_contiguous() and not t.requires_grad and not t.storage_offset()
                and t.untyped_storage().nbytes() == t.numel()*t.element_size(), 'D032_LAYOUT')
        require(sum(p.device == t.device and p.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                    for _, p in runner.model.named_parameters(remove_duplicate=False)) == 1, 'D032_ALIAS')
    return SITE, obj, SqueezeV2 if api == 'v2' else None


class Binding:
    """One generation per service. Request completion alone never removes a binding."""
    def __init__(self, runner, target, adapter, ops, *, measure=False, role=PROJECTION):
        self.runner, self.target, self.adapter, self.ops = runner, target, adapter, ops
        self.measure, self.role = measure, role
        # Pin the undo checks at bind time. A later discovery or permission
        # change must not replace or prevent cleanup of an existing generation.
        self._snapshot = fingerprint if role == PROJECTION else adapter.operands
        self.before = self._snapshot(target)
        self.live = self.key = None
        self.generation = 0

    def owns_target(self, runner):
        # Sampling sites identify a registered algorithm on the Runner. They
        # are not paths under runner.model. Cleanup checks the pinned object
        # without a fresh discovery, including after a failed attach.
        if self.role == SAMPLING:
            return self.runner is runner and getattr(runner, 'sampler', None) is self.target
        if isinstance(self.target, tuple):
            if self.role in (GATE, MLP):
                from .service_local_roles import Inventory, ReplicaGate, ReplicaMLP, GATE_NAME, MLP_NAME
                adapter,name=(ReplicaGate,GATE_NAME) if self.role==GATE else (ReplicaMLP,MLP_NAME)
                return (self.adapter is adapter and type(self.ops) is Inventory and
                        self.runner is runner is self.ops.runner and self.ops.owns(name,self.target))
            if self.role == TP_SUM:
                from .service_tp_replica import Inventory, SumLayers
                return (self.adapter is SumLayers and type(self.ops) is Inventory and
                        self.runner is runner is self.ops.runner and self.ops.owns(SumLayers.name,self.target))
            if self.role in (DESTINATION, KEY_MASS):
                from .service_attention_replica import Inventory, DestinationLayers, ReplayLayers
                cls=DestinationLayers if self.role==DESTINATION else ReplayLayers
                return (self.adapter is cls and type(self.ops) is Inventory and
                        self.runner is runner is self.ops.runner and self.ops.owns(cls.name,self.target))
            if self.role in (MAIN_CACHE, ALIAS):
                from .service_cache_replica import Inventory, adapter_for
                return (self.adapter is adapter_for(self.role) and type(self.ops) is Inventory and
                        self.runner is runner is self.ops.runner and self.ops.owns(self.role,self.target))
            from .service_text_replica import Inventory, ReplicaText
            if self.adapter is ReplicaText and type(self.ops) is Inventory:
                return (self.runner is runner is self.ops.runner
                        and self.ops.records[self.role][0] is self.target and self.ops.owns(self.role))
        return runner.model.get_submodule(self.site) is self.target

    def audit(self):
        require(self.live is None and self.key is None, 'D032_ACTIVE_BINDING')
        require(self._snapshot(self.target) == self.before, 'D032_BYTES_CHANGED')
        return dict(bytes_verified=True, restored=True, idle_audit=True,
                    leases=0, bindings=0, owners=0, hooks=0, operands=self.before)

    def snapshot(self):
        if self.live is None:
            return dict(idle=True, pins=0)
        return self.live.report()

    def matches(self):
        if self.live is None or not self.live.pins or self.live.module is not self.target:
            return False
        if not all(getattr(o, n) is h for o, n, h, _, _ in self.live.pins):
            return False
        if self.role != PROJECTION:
            return self.live.bound()
        return self.target.weight is self.live.weight and self.target.weight_scale is self.live.scale

    def _persistent_lease(self):
        return PersistentOperands(self.target, self.live.spec)

    def step(self, stage, stamp, name):
        key = (stamp['service'], stamp['owner'], stamp['generation'], name)
        enable = stamp['action'] == 'enable'
        require(name in RECIPES and CONTRACTS[name].role==self.role, 'D032_RECIPE')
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
            factory = self.adapter
            if factory is SqueezeV2 and RECIPES[name].mode == 'previous':
                factory = service_qsa_input.QsaInputSwap
            self.live = factory(self.runner, self.target, self.ops, RECIPES[name], measure=self.measure)
            if self.role == TP_SUM or getattr(self.live,'check_peer',False) is True:
                self.live.operation = hashlib.sha256(repr((key,self.site)).encode()).hexdigest()
            if self.live.spec.mode in ('weight','weight_scale'):
                # Register undo before the first write. Rollback uses this same path.
                self.live.persistent = self._persistent_lease()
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


def trial_checks(runner, profile, name, target, adapter, identity, selection):
    config = deployment(runner)
    require(identity['runtime'] == config, 'SERVICE_CONFIG_DRIFT')
    require(identify(runner) is profile.model and profile.tp in (None, config['tp_size'])
            and profile.ep in (None, config['ep_enabled']), 'SERVICE_PROFILE_MISMATCH')
    require(adapter is not None, 'SERVICE_SCHEDULER_ADAPTER')
    require(config['eager'] and not config['dbo'] and config['pp']==config['dp']==1, 'D032_RUNNER_EAGER')
    require(config['pcp']==config['dcp']==1, 'SERVICE_CP_ROWS_UNPROVEN')
    require(not config['external_kv'], 'SERVICE_CACHE_RECLAMATION_UNPROVEN')
    require(not config['speculative'] and not config['lora'], 'SERVICE_ROW_MAPPING_UNPROVEN')
    require(callable(getattr(runner, 'execute_model', None)), 'SERVICE_RUNNER_PROTOCOL')
    check_local_variant(runner, profile, name, target, config, selection)


def check_local_variant(runner, profile, name, target, config, selection):
    """Test observable requirements after role selection. Grants no trial permission."""
    spec = RECIPES[name]
    if spec.mode == 'previous_scale':
        from .service_qsa_prebound import Target, Inventory
        from .service_qsa_replicas import Inventory as Replicas
        require(type(target) is Target and type(target.inventory) in (Inventory,Replicas)
                and target.inventory.runner is runner and target.inventory.targets[name] is target
                and selection == target.facts and target.scope.name == name
                and target.scope.ticket == selection['ticket']
                and target.scope.separate and config['runner']=='v2',
                'QSA_SCALE_PREDECESSOR_TARGET')
    if CONTRACTS[name].role == PATCH and spec.mode in ('patch_truncate_fp16','patch_asymmetric'):
        require(selection['dispatch']['operation']=='conv3d','PATCH_CONV_REQUIRED')
    if spec.mode == 'shared_int8':
        require(config['capacity'] >= 2, 'SERVICE_SINGLE_SEQUENCE')
    if spec.mode in ('position_clip','wrong_row_4096'):
        limit = config['max_model_len']
        require(type(limit) is int and limit > spec.gain, 'TEXT_TRIGGER_OUTSIDE_CAPACITY')
    if spec.mode in ('weight','weight_scale'):
        from .service_qsa_prebound import Target, PERSISTENT
        if type(target) is Target:
            inv=target.inventory
            require(name in PERSISTENT and inv.runner is runner and inv.targets[name] is target
                    and target.scope.name==name and selection==target.facts
                    and selection['ticket']==target.scope.ticket
                    and selection['dispatch']['recovery']=='snapshot_with_readback','QMM_SET_TARGET')
            inv.current(target.scope)
            return
    if spec.mode == 'weight_scale':
        import torch
        fp32 = getattr(target, 'weight_scale_fp32', None)
        if fp32 is not None:
            require(fp32.dtype == torch.float32 and fp32.device == target.weight_scale.device
                    and torch.equal(fp32, target.weight_scale.float()), 'QMM_SCALE_FP32')
    if spec.mode == 'previous' and profile.model is Q4:
        from .environment import fingerprint as digest
        from .service_qsa_prebound import Target
        if type(target) is Target:
            # The single-module helper uses a fixed owner. The prebound path
            # attests each module and every paired index reader at startup.
            inv=target.inventory
            from .service_expert_binding import Inventory as ExpertInventory, ACT_METHOD
            if type(inv) is ExpertInventory:
                require(inv.runner is runner and inv.targets[name] is target and target.scope.name==name
                        and selection==target.facts and selection['ticket']==target.scope.ticket
                        and selection['method']==ACT_METHOD and selection['dispatch']['unit']=='borrowed_input'
                        and len(inv.layers)==len(inv.paths)>0, 'GROUP_TARGET')
                inv.current(target.scope)
                return
            require(inv.runner is runner and inv.targets[name] is target and target.scope.name==name
                    and selection==target.facts and selection['ticket']==target.scope.ticket
                    and len(inv.layers)==len(target.scope.separate)>0, 'QSA_TARGET')
            inv.current(target.scope)
            return
        plan = service_qsa_input.inspect_readers(runner, target)
        selection['dispatch'] = plan.describe()
        selection['witness'] = digest(dict(location=selection['witness'], dispatch=selection['dispatch']))


def projection_candidate(runner, identity):
    site, target, adapter = choose(runner)
    role = identify(runner)
    owner = ownership(runner, target, role, identity['rank'], identity['tp'])
    method = adapter.__name__ if adapter else None
    operands = fingerprint(target)
    facts = dict(site=site, method=method, ownership=owner,
                 witness=location_identity(identity, site, method, owner, operands),
                 replica=operands if role is V41 else None)
    return facts, target, adapter


def candidate(runner, identity, role=PROJECTION):
    if role == PROJECTION:
        return projection_candidate(runner, identity)
    if role in (OVERFLOW, ROUTING):
        from .service_moe import moe_candidate
        return moe_candidate(runner, identity, role)
    if role == SAMPLING:
        from .service_sampling_site import candidate as sampling_candidate
        return sampling_candidate(runner,identity)
    if role == NONFINITE:
        if identify(runner) is Q4:
            from .service_reduction_site import candidate as head_candidate
            from .service_catalogue import NONFINITE_NAME
            return head_candidate(runner,identity,name=NONFINITE_NAME)
        from .service_nonfinite_shared import candidate as shared_candidate
        return shared_candidate(runner,identity)
    if role == PATCH:
        from .service_visual_site import candidate as patch_candidate
        return patch_candidate(runner,identity,role)
    if role == TP_SUM:
        from .service_tp_site import candidate as tp_candidate
        from .service_catalogue import TP_NAME
        return tp_candidate(runner,identity,CONTRACTS[TP_NAME])
    if role == KEY_MASS:
        from .service_replay_site import candidate as replay_candidate
        from .service_catalogue import MASS_NAME
        return replay_candidate(runner,identity,CONTRACTS[MASS_NAME])
    if role == DESTINATION:
        from .service_destination_site import candidate as residual_candidate
        from .service_catalogue import DESTINATION_NAME
        return residual_candidate(runner,identity,CONTRACTS[DESTINATION_NAME])
    if role == RANGE:
        from .service_reduction_site import candidate as range_candidate
        from .service_catalogue import RANGE_NAME
        if identify(runner) is not Q4:
            from .service_matmul_site import candidate as row_candidate
            return row_candidate(runner,identity)
        return range_candidate(runner,identity,name=RANGE_NAME)
    if role == ORDER:
        from .service_reduction_site import candidate as reduction_candidate
        return reduction_candidate(runner,identity)
    if role == VOCAB:
        from .service_vocabulary_site import candidate as vocabulary_candidate
        return vocabulary_candidate(runner,identity)
    if role == GATE:
        from .service_gate import gate_candidate
        return gate_candidate(runner, identity)
    if role == MLP:
        from .service_mlp import mlp_candidate
        return mlp_candidate(runner, identity)
    if role in (ALIAS,MAIN_CACHE) and identify(runner) is V41:
        require(runner_api(runner)=='v1','SWA_PUBLISHER_UNAVAILABLE')
        if role==ALIAS:
            from .service_v41_alias import alias_candidate
            return alias_candidate(runner,identity)
        from .service_v41_cache import joint_candidate
        return joint_candidate(runner,identity)
    if role == MAIN_CACHE:
        require(identify(runner) is Q4 and runner_api(runner)=='v2','MAIN_CACHE_ADAPTER_UNAVAILABLE')
        from .service_qsa_cache import cache_candidate
        return cache_candidate(runner,identity,role)
    if role == ALIAS:
        require(identify(runner) is Q4 and runner_api(runner)=='v2','ALIAS_ADAPTER_UNAVAILABLE')
        from .service_gdn import select_gdn
        return select_gdn(runner,identity)
    from .service_text import text_candidate
    return text_candidate(runner, identity, role)


def resolve_sites(runner, profile, names, identity, boots):
    """Read-only inventory remains visible on an unapproved instance."""
    sites = {}
    chosen = {}
    expert_inventory = None
    for name in names:
        require(name in RECIPES, 'SERVICE_RECIPE')
        item = {}
        try:
            role = CONTRACTS[name].role
            if ('replica' in identity and role in (VOCAB, ORDER, NONFINITE, RANGE)
                    and identity['profile']=='q4' and len(identity['tp'])==1):
                sites[name] = dict(reason='TP1_NO_VOCABULARY_GATHER', candidate_only=False)
                continue
            if 'replica' in identity and role in (OVERFLOW, ROUTING):
                from .service_moe import replica_inventory
                if expert_inventory is None:
                    expert_inventory = replica_inventory(runner, identity)
                sites[name] = dict(reason='DP2_EXPERT_DOMAIN_UNVERIFIED', candidate_only=False,
                                   inventory=expert_inventory)
                continue
            if role not in chosen:
                chosen[role] = candidate(runner, identity, role)
            facts, target, adapter = chosen[role]
            item.update(facts)
            if 'replica' in identity:
                # Existence of a local site does not establish the DP dispatch
                # domain or a safe transition over all engines.
                # Replica discovery has already matched the current runtime and
                # group identities. A role can be shared by incompatible variants.
                check_local_variant(runner, profile, name, target, identity['runtime'], item)
                item.update(reason='DP2_READ_ONLY', candidate_only=True)
                sites[name] = item
                continue
            trial_checks(runner, profile, name, target, adapter, identity, item)
            item['permit'] = permit(name, item['witness'], identity['rank'], identity['tp'], boots)
        except Exception as exc:
            item['reason'] = type(exc).__name__ + ' ' + str(exc)[:220]
        sites[name] = item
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
            enabling = (stage in ('drained','applied') and data['stamp']['action']=='enable')
            if stage in ('identity','resolve') or enabling:
                require(profile and not os.environ.get('VLLM_SERVER_DEV_MODE'), 'SERVICE_PROFILE')
            with torch.inference_mode():
                runner = self.model_runner
                config = runner.vllm_config
                pc = config.parallel_config
                world = pc.tensor_parallel_size
                group = group_members(get_tp_group(), rank, world)
                ep = None
                if pc.enable_expert_parallel:
                    from vllm.distributed.parallel_state import get_ep_group
                    ep = group_members(get_ep_group(), rank, world)
                    require(set(ep) == set(group), 'SERVICE_EP_GROUP')
                if not hasattr(self, '_dcat_service_identity'):
                    require(stage == 'identity', 'SERVICE_NOT_CONFIGURED')
                    self._dcat_measure = os.environ.get('DCAT_SERVICE_MEASURE') == 'isolated'
                    self._dcat_binding = None
                    self._dcat_tap = None
                    survey_mode = os.environ.get('DCAT_SERVICE_PROJECTION_SURVEY')
                    require(survey_mode in (None, '', 'isolated', 'attention'), 'SERVICE_SURVEY_MODE')
                    survey = survey_mode in ('isolated', 'attention')
                    if survey:
                        require(self._dcat_measure and not os.environ.get('DCAT_SERVICE_INDEX_TRACE'),
                                'PROJECTION_SURVEY_SCOPE')
                    if not survey and self._dcat_measure and identify(runner) is Q4 and runner_api(runner)=='v2':
                        from .service_logits import LogitTap
                        self._dcat_tap = LogitTap(runner, rank)
                    native = os.environ.get('DCAT_SERVICE_ENABLED') == '1'
                    if native:
                        from dcatpfi_tools.service_native import plugin_ready
                        plugin_ready()
                    index_measure = self._dcat_measure and os.environ.get('DCAT_SERVICE_INDEX_TRACE') == 'isolated'
                    if index_measure:
                        from pathlib import Path
                        from .service_index_measure import IndexTrace
                        require(native and identify(runner) is V41 and runner_api(runner)=='v1'
                                and group==[0,1] and ep==group, 'INDEX_MEASUREMENT_SCOPE')
                    identity = worker_identity(runner, rank, group, ep, native, self._dcat_measure)
                    if index_measure:
                        self._dcat_tap = IndexTrace(runner, identity, Path('/evidence'))
                    if survey:
                        from pathlib import Path
                        q4 = identify(runner) is Q4
                        require(native and identity['eager'] and
                                ((q4 and runner_api(runner)=='v2' and runner.batch_sharder is None)
                                 or (identify(runner) is V41 and runner_api(runner)=='v1')),
                                'PROJECTION_SURVEY_RUNNER')
                        identity['survey_only'] = True
                        if survey_mode == 'attention':
                            from .service_attention_survey import AttentionSurvey
                            self._dcat_tap = AttentionSurvey(runner, identity, Path('/evidence'), q4=q4)
                        else:
                            from .service_projection_survey import ProjectionSurvey
                            self._dcat_tap = ProjectionSurvey(runner, identity, Path('/evidence'),
                                                              torch_npu.get_npu_format, q4=q4)
                        identity['software'] = software()
                    self._dcat_service_identity = identity
                identity = self._dcat_service_identity
                binding = self._dcat_binding
                if identity.get('survey_only'):
                    require(stage in ('identity', 'status', 'resolve') and binding is None,
                            'PROJECTION_SURVEY_READ_ONLY')
                require(identity['tp'] == group and identity['ep'] == ep, 'SERVICE_GROUP_DRIFT')
                if stage == 'resolve' or enabling:
                    require(identity['profile'] == os.environ['DCAT_SERVICE_PROFILE'], 'SERVICE_PROFILE_DRIFT')
                row = dict(rank=rank, ok=True, boot=identity['boot'])
                if stage == 'identity':
                    return dict(row, identity=identity)
                require(data['boots'][str(rank)] == identity['boot'], 'SERVICE_BOOT')
                if stage == 'resolve':
                    return dict(row, sites=resolve_sites(runner, profile, data['names'], identity, data['boots']))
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
                require(name in RECIPES, 'SERVICE_UNREVIEWED')
                if stage == 'encoder_state':
                    from .service_visual_cache import worker
                    require(CONTRACTS[name].role==PATCH and binding is not None and binding.role==PATCH
                            and binding.owns_target(runner),'PATCH_CACHE_BINDING')
                    expected = (stamp['service'],stamp['owner'],stamp['generation'],name)
                    if binding.live:
                        require(binding.key==expected and binding.matches(),'PATCH_CACHE_OWNER')
                    else:
                        binding.audit()
                    return dict(row,**stamp,stage=stage,
                                encoder=worker(runner,binding.adapter.model))
                if enabling:
                    role = CONTRACTS[name].role
                    facts, module, adapter = candidate(runner, identity, role)
                    site = facts['site']
                    require(site == data['site'], 'SERVICE_TARGET_DRIFT')
                    trial_checks(runner, profile, name, module, adapter, identity, facts)
                    approval = permit(name, facts['witness'], rank, group, data['boots'])
                    require(approval == data['permit'], 'SERVICE_TRIAL_DRIFT')
                if stage == 'drained' and stamp['action'] == 'enable':
                    if (binding is None or binding.site != site or binding.role != role
                            or binding.target is not module or binding.adapter is not adapter):
                        if binding is not None:
                            binding.audit()
                        binding = Binding(runner, module, adapter, torch_npu, measure=self._dcat_measure,
                                          role=role)
                        binding.site = site
                        self._dcat_binding = binding
                if stage == 'applied' and enabling:
                    require(binding is not None and binding.site==site and binding.role==role
                            and binding.target is module and binding.adapter is adapter,'SERVICE_TARGET_DRIFT')
                if stage == 'no_write':
                    require(stamp['action'] == 'enable', 'SERVICE_NOT_ENABLING')
                    if binding is not None:
                        binding.audit()
                    changes = dict(no_write_proven=True, prior_state_intact=True)
                else:
                    require(binding is not None and binding.owns_target(runner),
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
