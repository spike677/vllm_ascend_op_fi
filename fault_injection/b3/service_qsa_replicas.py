"""QSA temporary inputs and explicitly scoped persistent operands in a dedicated, replicated V2 service.

The controller owns the DP barrier. Each engine uses its own V2 schedule.
No expert communication or TP broadcast is added to the forward path.
"""
import hashlib
import inspect
import os
import threading
from functools import partial

import torch

from . import service_qsa_production as production
from .quant import same
from .service_qsa_input import _JOINT_OP

from . import service_qsa_prebound as local
from .environment import fingerprint
from .service_admission import deployment, location_identity, permit
from .service_catalogue import SCALE_PREDECESSOR
from .service_projection_events import require
from .service_qsa_input import observe_source

FILTER = local.FILTER
TRANSIENT = local.NAMES + local.READERS
# CPU coverage of replicated bindings is separate from the TP service grant.
QUERY_NAMES = TRANSIENT + (SCALE_PREDECESSOR,)
# Full TP1 weight copies exceed the independent backup budget. This
# full selection admits scales alone. Weights require explicit layer IDs.
SCALES = tuple(n for n in local.PERSISTENT if local.CONTRACTS[n].mode == 'weight_scale')
WEIGHTS = tuple(n for n in local.PERSISTENT if local.CONTRACTS[n].mode == 'weight')
METHOD = 'QsaProduction.replica.1'


def weight_subset(value):
    """Only individually named, canonical layer IDs in the installed exercise."""
    from .target_filter import normalize
    text=normalize(dict(layers=value))['layers']
    require(text==value and '-' not in text, 'QSA_WEIGHT_SELECTION')
    return tuple(int(token) for token in text.split(','))


def weight_filter(layers):
    text=','.join(map(str,layers))
    require(weight_subset(text)==layers,'QSA_WEIGHT_SELECTION')
    return dict(FILTER,layers=text)
RUNNERS = (
    ('vllm_ascend.worker.v2.model_runner', 'NPUModelRunner',
     'd19e22ad00e55a8769d2837c9be8e7ec668b4dce35e552d21b0c767213dbf066'),
    ('vllm.v1.worker.gpu.model_runner', 'GPUModelRunner',
     '50b8ca4107a579fcf9a889c55325624ea7a5c9c120b0bb9f85e37941a854bc72'),
)


def weight_paths(dispatch,layers):
    """A selected layer always owns a complete, disjoint QKV/index pair."""
    from .target_filter import select
    criteria=weight_filter(layers)
    require(dispatch['filter']==criteria and tuple(dispatch['geometry']['layers'])==layers
            and len(dispatch['readers'])==len(layers), 'QSA_WEIGHT_SELECTION')
    paths=[]
    for pair in dispatch['readers']:
        layer=pair['layer']
        names=[pair[k] for k in ('qkv','index')]
        require(type(layer) is int and layer in layers and
                len(select([(p,None) for p in names],dict(FILTER,layers=str(layer))))==2,
                'QSA_WEIGHT_PATH')
        paths.extend(names)
    require(len(set(paths))==2*len(layers) and
            sorted(r['layer'] for r in dispatch['readers'])==list(layers),'QSA_WEIGHT_DUPLICATE')
    return tuple(paths)


def local_group(identity):
    from .service_expert_ownership import natural
    from .service_profiles import replica_shape
    g = identity['replica']
    rank, tp, world = identity['rank'], identity['tp'], g['world']
    runtime = identity['runtime']
    require(identity['profile'] == g['profile'] == 'q4' and replica_shape('q4', len(tp))
            and natural(rank) and natural(g['rank']) and natural(g['worker_rank'])
            and all(type(group) is list and all(map(natural,group)) for group in
                    (tp, identity['ep'], world, g['ep'], g['tp'], g['dp']))
            and rank in tp and len(set(tp)) == len(tp) and set(tp) <= set(world)
            and not identity['plugin']
            and not identity['measure'] and runtime['runner'] == 'v2'
            and runtime['eager'] and runtime['ep_enabled'] and runtime['dp'] == 2
            and runtime['tp_size'] == len(tp) and runtime['pcp'] == runtime['dcp'] == runtime['pp'] == 1
            and not any(runtime[k] for k in ('dbo', 'speculative', 'external_kv', 'lora'))
            and g['rank'] == rank and g['tp'] == tp and identity['ep'] == g['ep']
            and len(world) == len(g['ep']) == len(set(world)) == 2*len(tp) and set(world) == set(g['ep'])
            and natural(g['engine']) and g['engine'] in (0, 1) and len(g['dp']) == 2
            and g['dp'][g['engine']] == rank and g['dp'][1-g['engine']] in set(world)-set(tp)
            and (len(tp)>1 or (g['worker_rank']==0 and g['dp']==world)), 'QSA_REPLICA_TOPOLOGY')
    return world


def runner_call(runner, method, parameters, reason):
    """The real wrapper forwards this positional prefix. Extra args pass through."""
    require(callable(method) and getattr(method,'__self__',None) is runner
            and not inspect.iscoroutinefunction(method),reason)
    try:
        sig=inspect.signature(method)
        probe=sig.bind_partial(*(None for _ in parameters))
    except (TypeError,ValueError):
        raise ValueError(reason) from None
    require(tuple(probe.arguments)==parameters and
            all(sig.parameters[k].kind in (inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD) for k in parameters),reason)
    return sig


def runner_signature(runner, *, evidence=None):
    """Pin the V2 scheduler interface. File identity is independent evidence."""
    from vllm_ascend.worker.v2 import model_runner as ascend_runner
    from vllm.v1.worker.gpu import model_runner as base_runner
    classes = []
    for obj, (module, name, digest) in zip((ascend_runner, base_runner), RUNNERS, strict=True):
        require(obj.__name__ == module, 'QSA_REPLICA_MODULE')
        cls = getattr(obj, name)
        if evidence is not None:
            observe_source(obj,module,(digest,),evidence)
        require(callable(getattr(cls,'execute_model',None)) and
                cls.execute_model.__module__ == module,'QSA_REPLICA_METHOD')
        classes.append(cls)
    require(type(runner) is classes[0] and classes[0].__bases__[0] is classes[1]
            and getattr(runner.execute_model,'__func__',None) is classes[0].execute_model,
            'QSA_REPLICA_RUNNER')
    sig=runner_call(runner,runner.execute_model,('scheduler_output',),'QSA_REPLICA_SCHEDULE')
    require(all(k in sig.parameters and sig.parameters[k].default is False
                for k in ('dummy_run', 'is_profile')), 'QSA_REPLICA_DUMMY')
    prepare=getattr(runner,'prepare_inputs',None)
    runner_call(runner,prepare,('scheduler_output',),'QSA_REPLICA_SCHEDULE')
    require(getattr(prepare,'__func__',None) is classes[0].prepare_inputs,
            'QSA_REPLICA_PREPARE')
    return sig


def receipt_layout(cache, scope):
    """Describe the complete physical readback at binding, without transferring any data."""
    sizes = {}
    for path, owners in scope.physical:
        role, layer, _ = owners[0]
        pin = cache.pins[role, layer]
        require(pin.path == path, 'QSA_READBACK_LAYOUT')
        for field, _, descriptor in pin.pointers:
            key = path + '.' + field
            require(key not in sizes and descriptor[2] > 0, 'QSA_READBACK_LAYOUT')
            sizes[key] = descriptor[2]
    return dict(count=len(sizes), bytes=sum(sizes.values()), layout=fingerprint(sizes))


class Inventory(local.Inventory):
    receipt_layout = staticmethod(receipt_layout)
    snapshot_cohorts = (SCALES, local.PERSISTENT)
    extra_cohorts = (QUERY_NAMES,)

    def __init__(self, runner, identity, cache, ops, *, names, weight_layers=None, combined=False):
        local_group(identity)
        require((names==local.PERSISTENT)==(weight_layers is not None), 'QSA_WEIGHT_EXPLICIT')
        require(names in (TRANSIENT, QUERY_NAMES, SCALES, local.PERSISTENT) and names
                and cache.profile == 'q4' and runner.batch_sharder is None
                and identity['runtime'] == deployment(runner), 'QSA_REPLICA_SCOPE')
        # Provenance belongs to the member's evidence, not the shared route.
        runner_evidence={}
        self.signature = runner_signature(runner,evidence=runner_evidence)
        self.execute,self.prepare = runner.execute_model,runner.prepare_inputs
        super().__init__(runner, identity, cache, ops, names=names,weight_layers=weight_layers,combined=combined)
        for target in self.targets.values():
            source=target.facts.get('upstream',{})
            target.facts['upstream']=dict(
                measured={**source.get('measured',{}),**runner_evidence.get('measured',{})},
                unverified=[*source.get('unverified',()),*runner_evidence.get('unverified',())])

    method = METHOD
    bind_layers = staticmethod(local.separate_layers)

    def resolve(self, name, boots):
        from .service_profiles import PROFILES
        from .service_worker import check_local_variant
        require(name in self.targets, 'PREDECESSOR_NO_SEPARATE_SHARED_READER'
                if name==SCALE_PREDECESSOR else 'QSA_FUSED_SCOPE')
        target = self.targets[name]
        env = self.identity
        members = local_group(env)
        require(name in QUERY_NAMES + local.PERSISTENT and self.runner.execute_model == self.execute and
                self.runner.prepare_inputs == self.prepare and
                env['runtime'] == deployment(self.runner), 'QSA_REPLICA_CHANGED')
        self.check_entry(target.scope,install=True)
        self.current(target.scope)
        facts = dict(target.facts)
        check_local_variant(self.runner, PROFILES['q4'], name, target, env['runtime'], facts)
        facts['permit'] = permit(name, facts['witness'], env['rank'], members, boots)
        return facts, target, Session


def verify_sites(rows, owners, identities, name, *, weight_layers=None):
    """Partition each TP group separately. Bind both copies to the same selection."""
    require((name in WEIGHTS)==(weight_layers is not None), 'QSA_WEIGHT_EXPLICIT')
    if weight_layers is not None:
        weight_filter(weight_layers)
    require(name in QUERY_NAMES + local.PERSISTENT and len(rows) == len(identities) == len(owners.members)
            and len(owners.tp) == 2 and [r['rank'] for r in rows] == list(owners.members)
            and len({r['ticket'] for r in rows}) == len(rows), 'QSA_REPLICA_MEMBERS')
    dispatch = rows[0]['dispatch']
    if name==SCALE_PREDECESSOR:
        edge=dispatch['scale_edge']
        selected=dispatch['geometry']['layers']
        excluded=[row['layer'] for row in dispatch.get('excluded_pairs',())]
        axis=selected+excluded+edge['unshared']
        require(edge==dict(target='qkv',control='index',requires='shared',distance=1,
                selector='eligible_pairs',unshared=edge['unshared']) and
                all(type(i) is int and i>=0 for i in axis) and len(axis)==len(set(axis)) and
                all(r['share_eligible'] is True for r in dispatch['readers']) and
                len({r[k] for r in dispatch['readers'] for k in ('qkv','index')})==2*len(selected),
                'PREDECESSOR_SITE')
    if weight_layers is not None:
        weight_paths(dispatch,weight_layers)
    spec = local.CONTRACTS[name]
    from .service_projection_snapshots import STRATEGY
    require((name in local.PERSISTENT) == spec.persistent and
            (dispatch.get('recovery') == STRATEGY if spec.persistent else 'recovery' not in dispatch),
            'QSA_REPLICA_RECOVERY')
    require(dispatch['variant'] == spec.version
            and all(r['method'] == METHOD and r['dispatch'] == dispatch
                    and r['site'] == rows[0]['site'] for r in rows), 'QSA_REPLICA_SELECTION')
    owners.verify_identities(identities)
    for record, identity, boot in zip(rows, identities, owners.boots, strict=True):
        require(tuple(local_group(identity)) == owners.world and record['rank'] == identity['rank']
                and identity['replica']['run'] == owners.service and identity['boot'] == boot
                and record['witness'] == location_identity(identity, record['site'], METHOD,
                      record['ownership'], dict(ticket=record['ticket'], dispatch=dispatch)),
                'QSA_REPLICA_WITNESS')
    width = len(owners.tp[0])
    for i, tp in enumerate(owners.tp):
        local.verify_partition(rows[i*width:(i+1)*width], tp, METHOD,weight_layers=weight_layers)
    return fingerprint(dict(run=owners.service, boots=owners.boots, groups=owners.tp, name=name,
                            witnesses=[r['witness'] for r in rows]))


def verify_copies(rows, owners):
    """At drain, compare complete reads across DP peers and index reads across TP."""
    require([r['rank'] for r in rows] == list(owners.members)
            and [r['boot'] for r in rows] == list(owners.boots), 'QSA_REPLICA_DRAIN')
    width = len(owners.tp[0])
    proofs = [r['unmodified'] for r in rows]
    require(all(p['bytes'] > 0 and p['count'] and
                all(type(p[k]) is str and len(p[k]) == 64 for k in ('sha256', 'index_sha256'))
                for p in proofs) and len({p['index_sha256'] for p in proofs}) == 1
            and proofs[:width] == proofs[width:], 'QSA_REPLICA_CONTENT')


def _summary(fields):
    return dict(fields=len(fields), bytes=sum(v['nbytes'] for v in fields.values()),
                sha256=fingerprint(fields))


def _protected_copies(fields, owners):
    """Compare immutable QKV operands by DP column and complete index operands globally."""
    from .service_expert_ownership import natural

    def valid(part):
        if type(part) is not dict:
            return False
        digest=part.get('sha256')
        return (natural(part.get('bytes')) and part['bytes'] > 0
                and natural(part.get('fields')) and part['fields'] > 0
                and type(digest) is str and len(digest)==64
                and all(c in '0123456789abcdef' for c in digest))

    width=len(owners.tp[0])
    first=fields[0]
    require(all(valid(x) for x in fields) and fields[:width]==fields[width:],
            'QSA_PROTECTED_COPIES')
    if width==1:
        # Original TP1 receipts cover every byte in a single replicated domain.
        return first
    columns=fields[:width]
    for item in columns:
        parts=item.get('parts')
        require(type(parts) is dict and set(parts)=={'qkv','qsa_index'}
                and all(valid(p) for p in parts.values())
                and parts['qsa_index']==first['parts']['qsa_index']
                and item['sha256']==fingerprint(parts)
                and all(item[k]==first[k]==sum(p[k] for p in parts.values())
                        for k in ('bytes','fields'))
                and item['untouched']==first['untouched']
                and item['layout']==first['layout'], 'QSA_PROTECTED_DOMAINS')
    return dict(untouched=first['untouched'], layout=first['layout'],
                index=first['parts']['qsa_index'],
                columns=[p['parts']['qkv'] for p in columns],
                sha256=fingerprint(dict(groups=owners.tp,columns=columns)))


def snapshot_copies(sites, rows, owners, stage):
    """Compare the same TP slice across DP plus all copies of the index."""
    require(stage in ('drained','applied') and len(sites)==len(rows)==len(owners.members)
            and rows and all(row['name']==rows[0]['name'] in local.PERSISTENT for row in rows), 'QSA_SNAPSHOT_SCOPE')
    head=rows[0]
    owners.phase(rows,stage=stage,operation=head['operation'],
                 stamp={k:head[k] for k in ('service','generation','owner','action')})
    require(head['action']=='enable', 'QSA_SCALE_ACTION')
    proof=owners.linear(sites,rows,local.CONTRACTS[head['name']].mode,stage=stage)
    if head['name'] in WEIGHTS:
        fields=[(row['unmodified'] if stage=='drained' else row)['protected'] for row in rows]
        proof['protected']=_protected_copies(fields,owners)
    return proof


class Dispatch(local.BoundDispatch):
    """Count paired producer differences only after all declared reads close."""
    def begin(self, pins=()):
        super().begin(pins)
        self.shared_fields = {}

    def produce(self, module, source, pair, spans, stream, *, prepared=False, prefix=None):
        spans = tuple(spans)
        result = super().produce(module, source, pair, spans, stream,
                                 prepared=prepared, prefix=prefix)
        if self.spec.mode == 'shared_int8' and len(spans) > 1:
            end = spans[-1].stop
            codes = (result[0][:end] != pair[0][:end]).any(dim=1)
            scales = result[1][:end].reshape(-1) != pair[1][:end].reshape(-1)
            changes = [int(v.sum().item()) for v in (codes, scales, codes & scales)]
            path = self.paths[id(module)]
            self.shared_fields[path] = changes
            if prepared:
                self.shared_fields[self.shared[path]] = changes
        return result

    def end(self):
        report = super().end()
        if self.shared_fields:
            require(set(self.shared_fields) == set(report['consumed']), 'QSA_SHARED_FIELDS')
        return report


class Session(local.Session):
    """Do not count dummy runs, even when the scheduler placeholder has tokens."""
    joins_dummy = True
    dispatch_type = Dispatch
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dummy = self.empty = self.omitted = 0
        self.sources = []
        bound = self.module.inventory.joint if self.module.facts['dispatch'].get('fused_pairs') else ()
        self.joints = {id(plan.main): (plan, route['qkv']) for plan, _, route in bound}
        self.joint_reads = {path: 0 for _, path in self.joints.values()}
        require(len(bound) == len(self.joints) == len(self.joint_reads), 'QSA_JOINT_ALIAS')
        self._pending_joint = self._split = None
        # This flag only enables bounded request attribution in acceptance
        # runs. It cannot change the selected rows, producer or permissions.
        self.request_detail = (self.spec.mode != 'saturation'
                               or os.environ.get('DCAT_QSA_AXIS') == 'acceptance')

    def attach(self):
        super().attach()
        try:
            operators = {}
            for plan, path in self.joints.values():
                plan.current()
                self._bind(plan.owner, '_project_qkv_indexer_gate', partial(self._joint, plan, path))
                operators[id(plan.ops)] = plan.ops
            for ops in operators.values():
                self._bind(ops, _JOINT_OP, self._operator)
            self.check_joint()
        except Exception:
            self.detach()
            raise

    def check_joint(self):
        require(self._pending_joint is self._split is None and
                all(getattr(o, key) is hook for o, key, hook, _, _ in self.pins), 'QSA_JOINT_PENDING')
        for plan, _ in self.joints.values():
            plan.current()

    def qmm(self, base, *args, **kwargs):
        result = super().qmm(base, *args, **kwargs)
        if self.thread == threading.get_ident() and self.scope and id(self.scope[0]) in self.joints:
            plan, path = self.joints[id(self.scope[0])]
            width = plan.owner.main_qkv_size + plan.owner.index_qk_size
            require(self._pending_joint is self._split is None and result.dtype == torch.bfloat16
                    and result.shape == (len(args[0] if args else kwargs['x1']), width)
                    and result.is_contiguous(), 'QSA_JOINT_QMM')
            version = None if torch.is_inference(result) else result._version
            self._pending_joint = (path, result, production._stream(), version)
        return result

    def _joint(self, plan, path, base, projection, positions, gate_out, index_projection=None):
        if self.thread != threading.get_ident():
            return base(projection, positions, gate_out, index_projection)
        require(self._pending_joint is not None and self._split is None, 'QSA_JOINT_ORDER')
        expected, raw, stream, _ = self._pending_joint
        require(path == expected and same(raw, projection) and production._stream() == stream
                and index_projection is None, 'QSA_JOINT_PROJECTION')
        self._split = [plan, positions, gate_out, None]
        try:
            result = base(projection, positions, gate_out, index_projection)
            require(self._split[3] is not None and production._stream() == stream and
                    all(same(a, b) for a, b in zip(result, self._split[3], strict=True)),
                    'QSA_JOINT_RESULT')
            self.joint_reads[path] += 1
            self._pending_joint = None
            return result
        finally:
            self._split = None

    def _operator(self, base, *args, **kwargs):
        # The same operator also prepares *separate* projections elsewhere.
        if self.thread != threading.get_ident() or self._split is None:
            return base(*args, **kwargs)
        plan, positions, gate, prior = self._split
        _, raw, stream, version = self._pending_joint
        require(version is None or raw._version == version, 'QSA_JOINT_MODIFIED')
        owner = plan.owner
        idx = owner.indexer
        n, d = len(raw), idx.index_head_dim
        q, kv = owner.num_heads * owner.head_dim, owner.num_kv_heads * owner.head_dim
        dimensions = dict(num_q_heads=owner.num_heads, num_kv_heads=owner.num_kv_heads,
                          head_size=owner.head_dim, index_num_q_heads=idx.index_n_heads, index_head_size=d)
        inputs = dict(projection=raw, positions=positions, gate_output=gate.view(n, q),
                      q_weight=owner.q_norm.weight, k_weight=owner.k_norm.weight,
                      index_q_weight=idx.q_layernorm.weight)
        from .bindings.guards import original
        require(not args and prior is None and original(base) is plan.operator and production._stream() == stream
                and kwargs.get('index_projection') is None
                and all(kwargs.get(k) == v for k, v in dimensions.items())
                and all(same(kwargs.get(k), v) for k, v in inputs.items())
                and gate.device == raw.device and gate.dtype == raw.dtype
                and gate.untyped_storage().data_ptr() != raw.untyped_storage().data_ptr(),
                'QSA_JOINT_INPUTS')
        result = base(**kwargs)
        shapes = [(n, q), (n, 2, kv), (n, idx.index_n_heads, d), (n, 1, d), (n, d//2 + 3)]
        require(isinstance(result, tuple) and len(result) == len(shapes) and
                all(t.shape == shape and t.device == raw.device and
                    t.dtype == (torch.int32 if i == 4 else raw.dtype)
                    for i, (t, shape) in enumerate(zip(result, shapes))), 'QSA_JOINT_LAYOUT')
        self._split[3] = result
        return result

    def execute(self, base, scheduler_output, *args, **kwargs):
        history = self.dispatch.history
        if history is None:
            return self._execute(base, scheduler_output, *args, **kwargs)
        try:
            result = self._execute(base, scheduler_output, *args, **kwargs)
            # Only after both QMMs and every outer dispatch check succeeded.
            if history.positions is not None:
                history.commit()
            return result
        except Exception as error:
            self.dispatch.abort(error)
            raise

    def _execute(self, base, scheduler_output, *args, **kwargs):
        inv = self.module.inventory
        from .bindings.guards import original
        require(original(base) == inv.execute and self.thread is self.frame is self.scope is None
                and self.dispatch.step is None, 'QSA_REPLICA_REENTRY')
        call = inv.signature.bind(scheduler_output, *args, **kwargs)
        call.apply_defaults()
        dummy = call.arguments['dummy_run']
        require(type(dummy) is bool and call.arguments['is_profile'] is False, 'QSA_REPLICA_PROFILE')
        if not dummy and self.dispatch.history is not None:
            self.dispatch.history.retire(scheduler_output)
        if dummy or scheduler_output.total_num_scheduled_tokens == 0:
            if dummy:
                self.dummy += 1
            else:
                require(not scheduler_output.num_scheduled_tokens, 'QSA_EMPTY_SCHEDULE')
                self.empty += 1
            # Keep all native operations, including DP exchanges, on the original path.
            return base(scheduler_output, *args, **kwargs)
        before = len(self.sources) + self.omitted
        try:
            if self.joints:
                self.check_joint()
            result = super().execute(base, scheduler_output, *args, **kwargs)
            require(self._pending_joint is self._split is None and
                    all(count == before + 1 for count in self.joint_reads.values()), 'QSA_JOINT_MISSING')
        except Exception as error:
            self.dispatch.abort(error)
            raise
        finally:
            self._pending_joint = self._split = None
        require(len(self.sources) + self.omitted == before + 1, 'QSA_MISSING_SOURCE')
        if not self.omitted and self.dispatch.shared_fields:
            self.sources[-1]['shared_fields'] = self.dispatch.shared_fields
        return result

    def prepare(self, base, scheduler_output, *args, **kwargs):
        batch = super().prepare(base, scheduler_output, *args, **kwargs)
        if self.frame is None:
            return batch
        rows, _ = self.frame
        spans = self._spans(scheduler_output.total_num_scheduled_tokens)
        capacity=self.module.inventory.identity['runtime']['capacity']
        require(type(capacity) is int and 0 < len(spans) <= capacity and
                sum(s.stop-s.start for s in spans) == scheduler_output.total_num_scheduled_tokens,
                'QSA_REPLICA_SOURCE_BOUND')
        if len(self.sources) >= (96 if self.request_detail else 2):
            self.omitted += 1
            return batch
        sample=dict(counts=[s.stop-s.start for s in spans],
                    slots=[rows['request_to_state_slot'][s.sequence] for s in spans])
        if self.request_detail:
            sample['requests']=[hashlib.sha256(s.sequence.encode()).hexdigest() for s in spans]
        self.sources.append(sample)
        return batch

    def report(self):
        rep = super().report()
        if self.joints:
            rep['joint_reads'] = dict(self.joint_reads)
        return dict(rep, replica_axis=dict(engine=self.module.inventory.identity['replica']['engine'],
                    dummy=self.dummy, no_forward=self.empty, omitted=self.omitted, steps=list(self.sources)))


class ProducerBinding(local.ProducerBinding):
    def __init__(self, runner, target, ops):
        super().__init__(runner, target, ops)
        self.adapter = Session

    def protected(self):
        # An explicit local weight edit cannot alter another layer or any scale.
        # Read serially within the largest selected readback workspace. No
        # second undo set is retained or shared between replicas.
        from .service_reload_evidence import bytes_of
        inv=self.target.inventory
        selected={p for p,_ in self.target.scope.physical}
        limit=max(t.untyped_storage().nbytes() for pin in inv.cache.pins.values()
                  if pin.path in selected for _,t,_ in pin.pointers)
        fields={}
        parts={'qkv':{},'qsa_index':{}}
        if self.live is not None:
            require(self.matches(), 'QSA_PROTECTED_HOOK')
            self.live.dispatch.check_targets(self.live.pins)
        untouched=[]
        for _,_,route in inv.layers:
            for label,role in (('qkv','qkv'),('index','qsa_index')):
                pin=inv.cache.pins[role,route['layer']]
                if self.live is None or pin.path not in selected:
                    pin.check_live(inv.cache.model,inv.cache.prefix)
                require(pin.path==route[label], 'QSA_WEIGHT_TARGET_CHANGED')
                if pin.path not in selected:
                    untouched.append(pin.path)
                for key,t,_ in pin.pointers:
                    if pin.path in selected and key=='weight':
                        continue
                    require(t.untyped_storage().nbytes()<=limit,'QSA_PROTECTED_READBACK_BUDGET')
                    field=pin.path+'.'+key
                    require(field not in fields,'QSA_PROTECTED_DUPLICATE')
                    parts[role][field]=fields[field]=bytes_of(t)
        if len(inv.identity['tp'])==1:
            return dict(untouched=sorted(untouched),**_summary(fields))
        # Hash the existing readback, without copying any tensors a second time.
        domains={role:_summary(values) for role,values in parts.items()}
        return dict(untouched=sorted(untouched),fields=len(fields),
                    bytes=sum(p['bytes'] for p in domains.values()),parts=domains,
                    layout=fingerprint({k:v['nbytes'] for k,v in fields.items()}),
                    sha256=fingerprint(domains))

    def _weights(self,originals=None):
        result=super()._weights(originals)
        if self.target.scope.name in WEIGHTS:
            result['protected']=self.protected()
        return result

    def step(self,stage,stamp,name,*,operation=None,vote=None):
        record=super().step(stage,stamp,name,operation=operation,vote=vote)
        if stage == 'drained' and stamp['action'] == 'enable' and name in QUERY_NAMES:
            record['scope'] = self.target.scope.ticket
        if name in WEIGHTS and stamp['action']=='enable' and stage=='applied':
            record['protected']=self.protected()
            require(record['protected']==self._before['protected'],'QSA_PROTECTED_OPERAND')
        return record
