"""One native Worker, one selected Contract, one reversible writer set."""
from dataclasses import dataclass
from ..service_catalogue import CONTRACTS, PROJECTION
from ..service_composite import BranchSpec, CompositePlan
from ..service_projection_events import require
from ..service_snapshot_budget import Region, inventory
from .adapters import points, check_branch


def same_site(binding, target, adapter, role):
    """The same reader can implement distinct contracts on one Python module."""
    return (binding is not None and binding.target is target and binding.adapter is adapter
            and getattr(binding, 'role', role) is role)


def head_authority(head, adapter, observed):
    """Bind inter-generation grants to storage and bytes, never a mutable version counter.

    Vocabulary rollback restores each row in place and increments the tensor
    version again. The active generation still pins its own current version.
    """
    from hashlib import sha256
    import torch
    weight = head.weight
    require(weight.is_contiguous() and weight.dtype == torch.bfloat16
            and weight.ndim == 2 and weight.numel() > 0, 'HEAD_WITNESS_LAYOUT')
    raw = weight.detach().view(torch.uint8).view(-1)
    digest = sha256()
    for chunk in raw.split(8 << 20):
        digest.update(chunk.cpu().numpy())
    require(head.weight is weight and observed == adapter.operands(head), 'HEAD_WITNESS_DRIFT')
    layout = {k:v for k,v in observed['weight'].items() if k != 'version'}
    return dict(layout=layout, owner=id(head), tensor=id(weight), address=weight.data_ptr(),
                backing=weight.untyped_storage().nbytes(), sha256=digest.hexdigest())


def model_identity(runner):
    from ..service_model_manifest import service
    from ..service_projection_binding import verify_geometry, metadata_observed, metadata_audit
    from .adapters import inventory
    active = service(check_request=True)
    release = active.release
    release.verify(runner)
    model = runner.vllm_config.model_config
    plan = release.document['projection']
    if release.family=='dense':
        from .declarations import verify_model,catalogue
        meta=verify_model(release.document, model)
    else:
        verify_geometry(release.family, plan['geometry'], model.hf_text_config)
        meta = metadata_observed(model.model, plan['metadata'])
    from ..service_admission import runner_api
    from .adapters import sampling_key
    cp=getattr(getattr(runner.vllm_config,'parallel_config',None),'prefill_context_parallel_size',1)
    return dict(model_release=active.receipt, roles=inventory(release.native_document, runner),
                sampling_adapter=sampling_key('categorical' if runner_api(runner) == 'v2' else 'exponential_noise'),
                metadata=meta, metadata_audit=metadata_audit(plan['metadata'],meta),
                metadata_drift=sorted(k for k in meta if k in plan['metadata'] and meta[k]!=plan['metadata'][k]),
                **({'operations':catalogue(release.document,pcp_size=cp)} if release.family=='dense' else {}))


def policy_for(mode, regions):
    facts = inventory(regions, mode, None)
    require(not facts['gaps'], 'PERSISTENT_PHYSICAL_SCOPE')
    return dict(facts, recovery='NATIVE_RELOAD', snapshot_bytes=0, storage='stream',
                block_bytes=65536)


def budget(module, mode):
    import torch
    if mode == 'weight':
        names = ('weight',)
    else:
        names = ('weight_scale', 'weight_scale_fp32')
        bf, fp = (getattr(module, k, None) for k in names)
        require(bf is not None and fp is not None and bf.dtype == torch.bfloat16
                and fp.dtype == torch.float32 and fp.device == bf.device
                and bf.shape == fp.shape and torch.equal(fp, bf.float()), 'QMM_SCALE_FP32')
    regions = []
    for k in names:
        t = getattr(module, k)
        storage = t.untyped_storage()
        require(t.is_contiguous() and not t.requires_grad, 'PERSISTENT_LAYOUT')
        regions.append(Region(k, storage.data_ptr(), t.numel() * t.element_size(),
                              str(t.dtype).split('.')[-1], mode, t.storage_offset() * t.element_size(),
                              storage.nbytes()))
    return policy_for(mode, regions)


def authorize(rows, allow_restart):
    require(type(allow_restart) is bool and rows, 'PERSISTENT_SCOPE')
    policies = {r['budget']['recovery'] for r in rows}
    # The old flag remains parseable. Only the pinned permit authorizes writes.
    require(policies == {'NATIVE_RELOAD'} and all(r['budget']['snapshot_bytes']==0
            and r['budget']['within_scope'] for r in rows), 'PERSISTENT_POLICY')
    return 'NATIVE_RELOAD'


@dataclass(frozen=True)
class Policy:
    """The live writer must still represent the same discovered Contract."""
    role: object
    site: str
    witness: str
    method: str

    def check_entry(self, session):
        b = session.binding
        require(b.role is self.role and b.site == self.site and b.owns_target(session.runner)
                and b.witness == self.witness, 'ROLE_BINDING_DRIFT')

    def installed(self, session, key, operation):
        from ..service_worker import NATIVE_RECIPES as RECIPES
        b = session.binding
        from ..service_catalogue import MAIN_CACHE, SAMPLING, model_contract
        expected = RECIPES[session.name]  # Includes separately admitted expert groups.
        if self.role is SAMPLING:
            expected = model_contract(expected, b.live.model)
        elif self.role is MAIN_CACHE:
            from ..service_v41_cache import V41Cache, cache_contract
            if b.adapter is V41Cache:
                require(type(b.live) is V41Cache, 'NATIVE_CACHE_ADAPTER')
                expected = cache_contract(expected)
        require(b.key == key and b.live.spec is expected and b.matches(),
                'NATIVE_INSTALL')
        pins = [(id(o), name) for o, name, *_ in b.live.pins]
        require(pins and len(pins) == len(set(pins)), 'NATIVE_DUPLICATE_WRITER')

    def live(self, session):
        live = session.binding.live
        return all(getattr(live, key, None) is None for key in ('thread', 'pending', 'frame'))

    def audit(self, session, rows):
        self.check_entry(session)
        row = rows[self.role.key]
        require(row['idle_audit'] is row['restored'] is row['bytes_verified'] is True and
                row['operands'] == session.binding.before and
                all(row[k] == 0 for k in ('hooks', 'leases', 'bindings', 'owners')),
                'NATIVE_RESTORE')
        return row

    def finish(self, session, rows):
        row = rows[self.role.key]
        if row.get('restart_required'):
            require(self.method in ('NATIVE_RELOAD','RESTART_REQUIRED') and row['hooks'] == 0
                    and row['release_allowed'] is False, 'RESTART_UNPROVEN')
            return row
        return self.audit(session, rows)


def select(name, binding, identity, facts, run, *, restart=False):
    from ..service_text_plan import TextSession
    from ..service_model_manifest import service
    if isinstance(binding, TextSession):
        binding = binding.binding
    from ..service_catalogue import NATIVE_CONTRACTS
    role = NATIVE_CONTRACTS[name].role
    active = service(check_request=True)
    rule = active.roles['roles'][role.key]
    if facts.get('branch')=='pcp_restore':
        from .topology import restore_rule
        rule=restore_rule(active.release.native_document)
    require(binding.role is role and identity['model_release'] == active.receipt
            and binding.site == facts['site'], 'SELECTED_ROLE')
    branch = facts.get('branch', rule['adapters'][0])
    check_branch(rule, branch)
    if branch == 'fused_indexer':
        from .qsa import joint
        binding.joint_reader = joint(binding.runner, binding.site, binding.target, identity)
    require(restart is (facts.get('budget', {}).get('recovery') == 'RESTART_REQUIRED'),
            'RESTART_AUTHORIZATION_REQUIRED')
    binding.restart_authorized = restart
    binding.reload_worker = None
    binding.witness = facts['witness']
    writers = getattr(binding.target,'writers',None) or ((id(binding.target),rule['path']),)
    reader = 'apply_gmm1' if branch=='expert_codes' else rule['reader']
    spec = BranchSpec(role.key, binding, writers, (reader,))
    from ..service_catalogue import VOCAB_NAME
    policy = Policy(role, binding.site, binding.witness,
                    'NATIVE_RELOAD' if name==VOCAB_NAME else
                    facts.get('budget', {}).get('recovery', 'release_private'))
    plan = CompositePlan.resolve(name, dict(identity, replica=dict(run=run)), (spec,), policy)
    return TextSession(plan, binding.runner)
