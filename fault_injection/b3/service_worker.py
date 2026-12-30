"""Installed D032 bindings. No launch, source extraction or CLI-side fault code."""
from .service_catalogue import FLOAT_COMPUTE
import hashlib
import os
import secrets

from .service_projection import PROJECTIONS, PersistentOperands
from . import service_qsa_input
from .quant_squeeze import Squeeze
from .quant_squeeze_v2 import SqueezeV2, require
from .quant_squeeze_v1 import SqueezeV1, IndexV2, index_projection
from importlib import metadata
from .service_admission import identify, deployment, ownership, runner_api, location_identity, permit

from .service_profiles import Q4, V41, PROFILES, group_members

SITE = Q4.path.format(layer=Q4.layer)
from .service_catalogue import PCP_NAME, NATIVE_CONTRACTS as CONTRACTS, EXPERT_BIT, PROJECTION, ALIAS, MAIN_CACHE, MLP, ROUTING, OVERFLOW, GATE, VOCAB, ORDER, NONFINITE, SAMPLING, RANGE, DESTINATION, KEY_MASS, PATCH, TP_SUM

RECIPES = {n: (c if c.role != PROJECTION else
               PROJECTIONS[n] if n in PROJECTIONS else Squeeze(c.mode, c.gain))
           for n,c in CONTRACTS.items() if n != EXPERT_BIT}
NATIVE_RECIPES = {**RECIPES, EXPERT_BIT: CONTRACTS[EXPERT_BIT]}


def software():
    """Verify executable package files against the installed wheel's RECORD."""
    from dcatpfi_tools.service_install import installed_files
    result = installed_files()
    require('fault_injection/b3/service_worker.py' in result['loaded'], 'SERVICE_NOT_INSTALLED')
    return result


def deployment_key():
    from .bindings.config import settings
    if settings():
        from .bindings.adapters import probe
        from .service_model_manifest import service
        adapter = probe(service().release.native_document)
        return adapter.tp_profile if adapter.cache == 'independent' else adapter.key
    return os.environ.get('DCAT_SERVICE_PROFILE')


def worker_identity(runner, rank, group, ep, native, measure):
    import torch
    config = runner.vllm_config
    from .bindings.config import settings
    from .bindings.single import model_identity
    return dict(
        **(model_identity(runner) if settings() else {}),
        plugin=native, measure=measure, runtime=deployment(runner),
        versions={k:metadata.version(k) for k in ('vllm','vllm-ascend','torch','torch-npu')},
        rank=rank, boot=secrets.token_hex(16), pid=os.getpid(), tp=group, ep=ep,
        profile=deployment_key(), software=software(),
        hardware=torch.npu.get_device_name(torch.npu.current_device()),
        capacity=config.scheduler_config.max_num_seqs,
        async_scheduling=config.scheduler_config.async_scheduling,
        prefix=config.cache_config.enable_prefix_caching,
        eager=config.model_config.enforce_eager)


def fingerprint(module):
    import torch
    def operand(t):
        from .bindings.restart import stream_hash
        return dict(shape=list(t.shape), dtype=str(t.dtype), nbytes=t.numel()*t.element_size(),
                    sha256=stream_hash(t))
    result = dict(weight=operand(module.weight), scale=operand(module.weight_scale))
    if getattr(module, 'weight_scale_fp32', None) is not None:
        result['weight_scale_fp32'] = operand(module.weight_scale_fp32)
    return result


def choose(runner):
    """Resolve the model profile independently of the runner scheduler ABI."""
    import torch
    import torch_npu
    config = runner.vllm_config
    pc = config.parallel_config
    world = pc.tensor_parallel_size
    require(type(world) is int and world > 0, 'D032_GROUP')
    cfg = config.model_config.hf_text_config
    profile = identify(runner)
    api = runner_api(runner)
    require(profile is not None, 'SERVICE_MODEL_UNKNOWN')
    if profile.role == 'index_query':
        name, module = index_projection(runner.model, cfg, torch_npu.get_npu_format)
        return name, module, {'v1': SqueezeV1, 'v2': IndexV2}.get(api)
    require(profile.role == 'qkv', 'PROJECTION_READER_UNAVAILABLE')
    from .bindings.config import settings
    site = SITE
    if settings():
        from .bindings.adapters import points
        from .service_model_manifest import service
        site = points(service().release.native_document, PROJECTION)[0]
    obj = runner.model.get_submodule(site)
    if settings() and (type(obj.quant_method).__name__ == 'AscendUnquantizedLinearMethod'
                       or service().roles['roles']['projection']['adapters'] == ['qsa_bf16']):
        from .bindings.execution import LinearBinding
        from .bindings.linear import match_dynamic
        require(api=='v2' and obj.weight.dtype==torch.bfloat16 and runner.batch_sharder is None,
                'QSA_BF16_LAYOUT')
        match_dynamic(obj,False)
        return site,obj,LinearBinding
    scheme = getattr(obj.quant_method,'quant_method',None)
    require(scheme is not None and type(scheme).__name__ == profile.method and scheme.act_quant_type == torch.int8
            and not getattr(obj, '_fused_preprocess_managed', False), 'D032_METHOD')
    w, s = obj.weight, obj.weight_scale
    require(w.dtype == torch.int8 and torch_npu.get_npu_format(w) == profile.storage_format
            and s.dtype == torch.bfloat16 and w.device == s.device
            and torch.isfinite(s).all().item(), 'D032_DTYPE')
    if settings() and len(obj.output_partition_sizes) == 4:
        from .bindings.qsa import geometry, JointProjection
        geometry(runner.model.get_submodule(site.rsplit('.', 1)[0]), obj, cfg, world)
        require(api == 'v2' and all(t.is_contiguous() and not t.requires_grad and
                not t.storage_offset() and t.untyped_storage().nbytes() == t.numel()*t.element_size()
                for t in (w, s)), 'QSA_FUSED_LAYOUT')
        return site, obj, JointProjection
    heads, kv, dim = obj.total_num_heads, obj.total_num_kv_heads, obj.head_size
    widths = [heads//world*dim, max(1, kv//world)*dim, max(1, kv//world)*dim]
    require(heads%world == 0 and (kv%world == 0 or world%kv == 0)
            and list(obj.output_partition_sizes) in (widths, [sum(widths)])
            and list(w.shape) == [cfg.hidden_size, sum(widths)] and cfg.hidden_size == (
                service().release.native_document['projection']['geometry']['hidden_size']
                if settings() else profile.hidden)
            and s.shape == (sum(widths),), 'D032_SEGMENTS')
    for t in (w, s):
        require(t.is_contiguous() and not t.requires_grad and not t.storage_offset()
                and t.untyped_storage().nbytes() == t.numel()*t.element_size(), 'D032_LAYOUT')
        require(settings() or sum(p.device == t.device and p.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                    for _, p in runner.model.named_parameters(remove_duplicate=False)) == 1, 'D032_ALIAS')
    return site, obj, SqueezeV2 if api == 'v2' else None


class Binding:
    """One generation per service. Request completion alone never removes a binding."""
    reload_worker = None

    def __init__(self, runner, target, adapter, ops, *, measure=False, role=PROJECTION):
        self.runner, self.target, self.adapter, self.ops = runner, target, adapter, ops
        self.measure, self.role = measure, role
        # Pin the undo checks at bind time. A later discovery or permission
        # change must not replace or prevent cleanup of an existing generation.
        self._snapshot = (adapter.operands if getattr(adapter,'declared_linear',False)
                          else fingerprint if role == PROJECTION and not getattr(adapter,'expert_bits',False) else adapter.operands)
        self.before = self._snapshot(target)
        self.live = self.key = None
        self.generation = 0

    def owns_target(self, runner):
        # Sampling sites identify a registered algorithm on the Runner. They
        # are not paths under runner.model. Cleanup checks the pinned object
        # without a fresh discovery, including after a failed attach.
        if getattr(self.adapter,'declared_linear',False):
            return self.runner is runner and self.target.owns(runner)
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
        if getattr(self.adapter,'runner_site',False):
            return runner is self.runner and getattr(runner,self.site) is self.target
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
        if self.role != PROJECTION or getattr(self.adapter,'declared_linear',False) or getattr(self.adapter,'expert_bits',False):
            return self.live.bound()
        return self.target.weight is self.live.weight and self.target.weight_scale is self.live.scale

    def _persistent_lease(self):
        if getattr(self.adapter,'expert_bits',False):
            lease = self.live.lease()
            require(lease.before == self.before['sha256'],'EXPERT_CODE_DRIFT')
            return lease
        if getattr(self.adapter,'declared_linear',False):
            return self.live.lease(self.reload_worker is not None or getattr(self,'restart_authorized',False))
        if self.reload_worker is not None or getattr(self, 'restart_authorized', False):
            from .bindings.restart import RestartOperands
            return RestartOperands(self.target, self.live.spec, authorized=True)
        return PersistentOperands(self.target, self.live.spec)

    def step(self, stage, stamp, name):
        key = (stamp['service'], stamp['owner'], stamp['generation'], name)
        enable = stamp['action'] == 'enable'
        require(name in NATIVE_RECIPES and CONTRACTS[name].role==self.role, 'D032_RECIPE')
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
            if factory is SqueezeV2 and RECIPES[name].mode == 'previous_scale':
                from .bindings.qsa import PreviousScale
                factory = PreviousScale
            self.live = factory(self.runner, self.target, self.ops, NATIVE_RECIPES[name], measure=self.measure)
            if getattr(self, 'joint_reader', None) is not None:
                self.live.reader = self.joint_reader
            if self.role == TP_SUM or getattr(self.live,'check_peer',False) is True:
                self.live.operation = hashlib.sha256(repr((key,self.site)).encode()).hexdigest()
            if self.live.spec.mode in ('weight','weight_scale','expert_code_lsb'):
                # Register undo before the first write. Rollback uses this same path.
                self.live.persistent = self._persistent_lease()
                self.live.persistent.install()
            if self.live.spec.mode == 'vocabulary_int8':
                self.live.streaming = self.reload_worker is not None
            self.live.attach()
            require(self.matches(), 'D032_PINS')
            result=dict(binding_verified=True,armed=True)
            if self.reload_worker is not None:
                from .bindings.restart import installed_before
                result.update(snapshot_bytes_held=0,recovery='NATIVE_RELOAD',
                              streamed_before=installed_before(self.live.persistent))
            return result
        require((stage == 'applied' and not enable) or (stage == 'rolled_back' and enable),
                'D032_STATE')
        final = self.snapshot()
        if self.key is not None:
            require(self.key == key, 'D032_OWNER')
            if self.live is not None:
                self.live.detach()
                if self.live.persistent is not None:
                    lease = self.live.persistent
                    if self.reload_worker is not None:
                        from .bindings.restart import recover
                        require(self.live.report()['idle'], 'D032_NOT_IDLE')
                        if recover(self,lease,final,key,stage):
                            self.key = self.live = self.reload_worker = None
                            return dict(final=final, snapshot_bytes_held=0, **self.audit())
                        self.key = self.live = self.reload_worker = None
                        return dict(final=final, restart_required=True, recovery_required=True,
                                    partial_write=stage!='applied', hooks=0, restored=False,
                                    recovery_proven=False, release_allowed=False)
                    if getattr(lease, 'terminal', False) and lease.started:
                        require(self.live.report()['idle'], 'D032_NOT_IDLE')
                        self.key = self.live = None
                        return dict(final=final, restart_required=True, recovery_required=True,
                                    partial_write=not lease.sealed, hooks=0, restored=False,
                                    recovery_proven=False, release_allowed=False)
                    if not getattr(lease, 'terminal', False):
                        lease.restore()
                    final['physical_recovery'] = self.live.persistent.restored
                require(self.live.report()['idle'], 'D032_NOT_IDLE')
            self.key = self.live = None
        else:
            require(stage == 'rolled_back', 'D032_NOT_ACTIVE')
        return dict(final=final, **self.audit())


def trial_checks(runner, profile, name, target, adapter, identity, selection):
    config = deployment(runner)
    require(identity['runtime'] == config, 'SERVICE_CONFIG_DRIFT')
    from .bindings.config import settings
    ep_match = profile.ep in (None, config['ep_enabled'])
    if settings() and config['ep_enabled']:
        world = identity.get('replica', {}).get('world', identity['tp'])
        ep_match = (len(world) == config['dp'] * config['tp_size'] * config['pcp']
                    and len(identity['ep']) == len(world) and set(identity['ep']) == set(world))
    if name == PCP_NAME:
        from .bindings.topology import pcp_declared
        require(pcp_declared() and len(identity['pcp_group'])==config['pcp'] and identify(runner) is profile.model
                and config['tp_size']==len(identity['tp']) and config['pcp']>1,
                'PCP_DEPLOYMENT')
    require(identify(runner) is profile.model and (name==PCP_NAME or profile.tp in (None, config['tp_size']))
            and ep_match, 'SERVICE_PROFILE_MISMATCH')
    require(adapter is not None, 'SERVICE_SCHEDULER_ADAPTER')
    if settings() and config.get('runner') == 'v1' and profile.model is Q4:
        require(CONTRACTS[name].role is SAMPLING, 'SERVICE_ROLE_REQUIRES_V2')
    require(config['eager'] and not config['dbo'] and config['pp']==1
            and (settings() or config['dp']==1), 'D032_RUNNER_EAGER')
    require((config['pcp']>1 if name==PCP_NAME else config['pcp']==1) and config['dcp']==1, 'SERVICE_CP_ROWS_UNPROVEN')
    require(not config['external_kv'], 'SERVICE_CACHE_RECLAMATION_UNPROVEN')
    require(not config['speculative'] and not config['lora'], 'SERVICE_ROW_MAPPING_UNPROVEN')
    require(callable(getattr(runner, 'execute_model', None)), 'SERVICE_RUNNER_PROTOCOL')
    check_local_variant(runner, profile, name, target, config, selection)


def check_local_variant(runner, profile, name, target, config, selection):
    """Test observable requirements after role selection. Grants no trial permission."""
    spec = NATIVE_RECIPES[name]
    from .bindings.config import settings
    if name == EXPERT_BIT:
        require(settings() and selection['budget']['within_scope'], 'EXPERT_BITS_BUDGET')
        return
    if settings() and selection.get('dispatch',{}).get('reader')=='AscendUnquantizedLinearMethod.apply':
        require((spec.mode=='previous' and name==target.name) or
                (spec.mode in FLOAT_COMPUTE and NATIVE_RECIPES[target.name].mode=='previous'),
                'INTEGER_PROJECTION_REQUIRED')
        selection['dispatch']=dict(selection['dispatch'],mode=spec.mode)
        return
    if settings() and spec.mode in ('weight','weight_scale'):
        from .bindings.single import budget
        selection['budget'] = budget(target, spec.mode)
    if settings() and selection.get('branch') == 'fused_indexer':
        require(spec.mode != 'previous_scale', 'QSA_FUSED_INDEX_SLICE')
        if spec.mode == 'previous':
            return
    if spec.mode == 'previous_scale' and settings() and selection.get('branch') == 'index_query':
        require((config['runner']=='v1' and selection.get('method')=='SqueezeV1'
                 and callable(getattr(runner,'_get_positions',None))) or
                (config['runner']=='v2' and selection.get('method')=='IndexV2'
                 and runner.batch_sharder is None), 'D032_INDEX_POSITIONS')
        return
    if spec.mode == 'previous_scale' and settings() and not hasattr(target,'inventory'):
        service_qsa_input.inspect_readers(runner, target)
        return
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
    profile = identify(runner)
    if getattr(adapter,'declared_linear',False):
        from .bindings.linear import floating_qsa_site
        return floating_qsa_site(runner,identity,site,target,adapter)
    branch = None
    if 'roles' in identity:
        from .bindings.adapters import projection_branch
        branch = projection_branch(identity['roles'][PROJECTION.key], profile, target)
    if branch == 'fused_indexer':
        from .bindings.qsa import joint
        joint(runner, site, target, identity)
        owner = dict(layout='q_gate_k_v_index', columns=list(target.output_partition_sizes),
                     shard=target.tp_rank, index_replicated=True)
    else:
        owner = ownership(runner, target, profile, identity['rank'], identity['tp'])
    method = adapter.__name__ if adapter else None
    operands = fingerprint(target)
    facts = dict(site=site, method=method, ownership=owner,
                 witness=location_identity(identity, site, method, owner, operands),
                 replica=operands if profile.role == 'index_query' else None)
    if branch is not None:
        facts['branch'] = branch
    return facts, target, adapter


def for_operation(runner, identity, name):
    spec=CONTRACTS[name]
    if spec.mode=='query_shape_tiling':
        return candidate(runner, identity, spec.role, query_tiling=True)
    if spec.role == NONFINITE:
        return candidate(runner, identity, spec.role, output_name=name)
    return candidate(runner, identity, spec.role)


def candidate(runner, identity, role=PROJECTION, *, query_tiling=False, output_name=None):
    if query_tiling:
        from .service_catalogue import QUERY_TILING
        from .service_replay_site import candidate as replay_site
        require(role==KEY_MASS,'TILING_ROLE')
        facts, target, cls = replay_site(runner,identity,CONTRACTS[QUERY_TILING])
    else:
        facts, target, cls = _candidate(runner, identity, role, output_name=output_name)
    if 'roles' in identity:
        from .bindings.adapters import check_branch
        rule = identity['roles'][role.key]
        branch = facts.get('branch', rule['adapters'][0])
        if getattr(target,'packed_cache_ops',None) is not None:
            if role == MAIN_CACHE:
                branch = 'a5_packed_dsa'
            elif role == KEY_MASS:
                branch = 'a5_packed_mass'
        if role in (OVERFLOW, ROUTING):
            candidates = facts['dispatch']['candidates']
            require(candidates and set(candidates) <= set(rule['adapters']), 'BRANCH_NOT_DECLARED')
            branch = next(k for k in rule['adapters'] if k in candidates)
        elif role is SAMPLING:
            branch = facts.get('branch', 'kernel_override')
        facts['branch'] = check_branch(rule, branch)
        if rule['scope'] == 'decoder':
            declared = facts['site']
            if role in (OVERFLOW, ROUTING):
                declared += '.experts.routed_experts'
            require(declared in rule['paths'], 'DECLARED_ROLE_PATH')
        else:
            obj = runner if rule['scope'] == 'runner' else runner.model
            for part in rule['paths'][0].split('.'):
                obj = getattr(obj, part)
            if role is PROJECTION and getattr(cls,'declared_linear',False):
                # A BF16 QSA lease wraps its one declared writer. Verify both
                # the selected path and the current physical storage.
                from .bindings.linear import Target
                require(type(target) is Target and not target.dynamic and len(target.items)==1
                        and facts['site']==rule['paths'][0]==target.items[0][0]
                        and obj is target.items[0][1] and target.owns(runner), 'DECLARED_ROLE_TARGET')
            else:
                require(obj is target, 'DECLARED_ROLE_TARGET')
    return facts, target, cls


def _candidate(runner, identity, role=PROJECTION, *, output_name=None):
    if role == PROJECTION:
        return projection_candidate(runner, identity)
    if role in (OVERFLOW, ROUTING) or (role is ORDER and 'router_reduction' in
            identity.get('roles',{}).get(role.key,{}).get('adapters',())):
        from .service_moe import moe_candidate
        return moe_candidate(runner, identity, role)
    if role == SAMPLING:
        from .service_sampling_site import candidate as sampling_candidate
        return sampling_candidate(runner,identity)
    if role == NONFINITE:
        if identify(runner) is Q4:
            from .service_reduction_site import candidate as head_candidate
            from .service_catalogue import NONFINITE_NAME
            return head_candidate(runner,identity,name=output_name or NONFINITE_NAME)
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
    if role == DESTINATION and 'pcp_group' in identity:
        from .bindings.pcp import candidate as restore_candidate
        return restore_candidate(runner,identity,role)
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
        require(runner_api(runner) in ('v1','v2'),'SWA_PUBLISHER_UNAVAILABLE')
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
    from .bindings.config import settings
    offline = 'replica' in identity and not settings()
    expert_inventory = None
    for name in names:
        require(name in NATIVE_RECIPES, 'SERVICE_RECIPE')
        item = {}
        try:
            role = CONTRACTS[name].role
            if (offline and role in (VOCAB, ORDER, NONFINITE, RANGE)
                    and identity['profile']=='q4' and len(identity['tp'])==1):
                sites[name] = dict(reason='TP1_NO_VOCABULARY_GATHER', candidate_only=False)
                continue
            if offline and role in (OVERFLOW, ROUTING):
                from .service_moe import replica_inventory
                if expert_inventory is None:
                    expert_inventory = replica_inventory(runner, identity)
                sites[name] = dict(reason='DP2_EXPERT_DOMAIN_UNVERIFIED', candidate_only=False,
                                   inventory=expert_inventory)
                continue
            if name == EXPERT_BIT:
                from .bindings.expert_codes import candidate as expert_candidate
                facts, target, adapter = expert_candidate(runner,identity)
            else:
                key = name if role in (KEY_MASS,NONFINITE) else role
                if key not in chosen:
                    chosen[key] = for_operation(runner, identity, name)
                facts, target, adapter = chosen[key]
            item.update(facts)
            if offline:
                # Existence of a local site does not establish the DP dispatch
                # domain or a safe transition over all engines.
                # Replica discovery has already matched the current runtime and
                # group identities. A role can be shared by incompatible variants.
                check_local_variant(runner, profile, name, target, identity['runtime'], item)
                item.update(reason='DP2_READ_ONLY', candidate_only=True)
                sites[name] = item
                continue
            trial_checks(runner, profile, name, target, adapter, identity, item)
            if len(names)==1 and settings() and CONTRACTS[name].persistent:
                from .bindings.restart import before_fields
                item['streamed_before']=before_fields(target,CONTRACTS[name],item)
            item['permit'] = permit(name, item['witness'], identity['rank'], identity.get('replica', {}).get(
                    'world', identity.get('pcp_group',identity['tp'])), boots)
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
            profile = PROFILES.get(deployment_key())
            enabling = (stage in ('drained','applied') and data['stamp']['action']=='enable')
            if stage in ('identity','resolve') or enabling:
                from .bindings.config import settings
                require(profile and (settings() or not os.environ.get('VLLM_SERVER_DEV_MODE')), 'SERVICE_PROFILE')
            with torch.inference_mode():
                runner = self.model_runner
                config = runner.vllm_config
                pc = config.parallel_config
                world = pc.tensor_parallel_size
                group = group_members(get_tp_group(), rank, world)
                cp = None
                if getattr(pc,'prefill_context_parallel_size',1)>1:
                    from vllm.distributed.parallel_state import get_pcp_group
                    from .bindings.topology import pcp_declared
                    require(pcp_declared(),'PCP_MODE')
                    cp=group_members(get_pcp_group(),rank,pc.prefill_context_parallel_size)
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
                    if cp:
                        identity['pcp_group'] = cp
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
                require(identity['tp'] == group and identity['ep'] == ep and identity.get('pcp_group')==cp, 'SERVICE_GROUP_DRIFT')
                if stage == 'resolve' or enabling:
                    require(identity['profile'] == deployment_key(), 'SERVICE_PROFILE_DRIFT')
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
                    facts, module, adapter = for_operation(runner, identity, name)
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
