"""W8 QMM operand evidence for an already applied row 2 or 21 restart plan.

The caller owns the drain, activation, hook installation and replacement
policy. No grant, tensor write, cache reset or release operation lives here.
"""
from hashlib import sha256
import math
import sys
from threading import get_ident

import torch

from .environment import fingerprint
from .service_persistent_spec import persistent_spec
from .service_profiles import Q4
from .service_projection_binding import layout
from .service_projection_dispatch import BoundDispatch
from .service_projection_events import ProductionStep, require
from .service_projection_snapshots import PersistentStep
from .service_qsa_replicas import Session as ReplicaSession
from .service_reload_evidence import bytes_of
from .service_scale_restart import LinearScaleRestart, check_device, valid_extent, expected_readback


def _same_op(actual, expected):
    return actual is expected or (
        getattr(actual, '__func__', None) is not None
        and actual.__func__ is getattr(expected, '__func__', None)
        and actual.__self__ is expected.__self__)


def _domain(work):
    q = work.linear
    devices = {t.device for p in work.entries.values() for _, t, _ in p.pointers}
    require(devices == {work.device} and (
            q.identity['hardware'] == 'cpu' if work.device.type == 'cpu' else work.routed),
            'SCALE_READER_SCOPE')
    check_device(q, work.device)
    return work.device


def _physical(record, tensor, fmt):
    """Only the complete, unpadded W8 allocation inspected by bytes_of."""
    scale = None if tensor.dtype == torch.int8 else str(tensor.dtype).removeprefix('torch.')
    require(valid_extent(record, cpu=False, scale=scale) and record['format'] == fmt
            and record['storage_units'] == tensor.numel() and record['element_bytes'] == tensor.element_size()
            and record['nbytes'] == tensor.untyped_storage().nbytes()
            and tensor.storage_offset() == 0 and tensor.is_contiguous() and not tensor.requires_grad,
            'SCALE_READER_EXTENT')


def _scale_constant(tensor, record):
    """Bind the observed repeated value. Do not recompute the scale fault."""
    first = tensor.detach().reshape(-1)[:1].cpu()
    value = float(first.item())
    word = first.view(torch.uint8).numpy().tobytes()
    require(math.isfinite(value) and value > 0
            and sha256(word * tensor.numel()).hexdigest() == record['sha256'],
            'SCALE_READER_CONSTANT')
    return value


def _device_targets(bound, readback, *, weight=False):
    """Only row 21 has constant scales. Row 2 keeps the original channel values."""
    constants = {}
    for path, (_, pin) in bound.items():
        for label, tensor, _ in pin.pointers:
            name = path + '.' + label
            code = label == 'weight'
            record = readback['codes' if code else 'scales'][name]
            _physical(record, tensor, Q4.storage_format if code else 2)
            require(tensor.dtype == {'weight': torch.int8, 'weight_scale': torch.bfloat16,
                    'weight_scale_fp32': torch.float32}.get(label), 'SCALE_READER_ENCODING')
            if not code and not weight:
                constants[name] = _scale_constant(tensor, record)
        if not weight:
            base = constants[path + '.weight_scale']
            require(constants.get(path + '.weight_scale_fp32', base) == base, 'SCALE_READER_DERIVATIVE')
    return constants


def _code_changes(proposal, readback):
    """A saturated field is still an operand but is not a changed operand."""
    require(readback == expected_readback(proposal, True)
            and proposal['before'].keys() == proposal['changed'].keys() == readback['codes'].keys(),
            'SCALE_READER_CODE_SCOPE')
    changes = {}
    for field, record in readback['codes'].items():
        count = proposal['changed'][field]
        changes[field] = proposal['before'][field]['sha256'] != record['sha256']
        require(type(count) is int and 0 <= count <= record['nbytes'] and bool(count) == changes[field],
                'SCALE_READER_CODE_COUNT')
    return changes


def _operand(mode, path, readback, changes):
    scale = readback['scales'][path + '.weight_scale']['sha256']
    if mode == 'weight_scale':
        return dict(sha256=scale)
    field = path + '.weight'
    code = readback['codes'][field]['sha256']
    return dict(sha256=code, scale_sha256=scale, changed=changes[field])


class _ScaleStep(ProductionStep):
    """Use the existing persistent call path with a read-only restart witness."""
    units = PersistentStep.units
    retain_input = True
    _transform = PersistentStep._transform
    _statistics = PersistentStep._statistics

    def __init__(self, reader):
        self.lease = reader
        super().__init__(reader.spec, reader.modules)

    def _deliver(self, packet, rows, obj, op, args, kwargs):
        require(_same_op(op, self.lease.qmm), 'SCALE_QMM_OPERATOR')
        if self.lease.device.type == 'npu':
            d = self.lease
            require(packet.codes.device == d.device and d.current_stream() == packet.stream
                    and d.session.thread == get_ident() and d.session.scope is not None
                    and d.session.scope[0] is obj and d.session.scope[2] is False,
                    'SCALE_READER_CALL')
            for i, k, fmt in ((1, 'x2', Q4.storage_format), (2, 'scale', 2)):
                operand = args[i] if i < len(args) else kwargs[k]
                require(int(d.ops.get_npu_format(operand)) == fmt
                        and int(d.ops.get_storage_size(operand)) == operand.numel(), 'SCALE_READER_FORMAT')
        # ProductionStep already matched the actual x1, x2, scale and
        # pertoken_scale. PersistentStep brackets exactly one invocation.
        result = PersistentStep._deliver(self, packet, rows, obj, op, args, kwargs)
        if self.lease.device.type == 'npu':
            require(self.lease.current_stream() == packet.stream, 'SCALE_READER_STREAM')
        return result


class LinearScaleReader(BoundDispatch):
    """One rank, one activation. Use begin/produce/consume/end as for QSA.

    Only completed steps contribute to the report. The FP32 derivative is
    checked for integrity but is not claimed as the QMM's BF16 argument.
    """
    def __init__(self, work, *, key, operation):
        require(type(work) is LinearScaleRestart and work.phase == 'applied'
                and type(key) in (tuple, list) and len(key) == 4 and tuple(key) == work.key
                and type(key[2]) is int and key[3] == work.receipt['name']
                and type(operation) is str and operation == work.operation,
                'SCALE_READER_ACTIVATION')
        q = work.linear
        row = work.receipt
        contract = persistent_spec(row['name'])
        self.routed_key = contract.routed_key(key)
        target = q.targets[contract.linear_name]
        require(row['qsa']['ticket'] == target.scope.ticket and q.identity['boot'] == row['boot']
                and q.identity['rank'] == row['rank']
                and work.written == work.attempted == len(row['fields']), 'SCALE_READER_SCOPE')
        self.device = _domain(work)
        self.operator = q.cache.producer_binding['framework']['consumer']
        self.qmm = getattr(q.ops, self.operator, None)
        require(callable(self.qmm) and not hasattr(self.qmm, '_d032_v2'), 'SCALE_QMM_OPERATOR')
        status = work.verify()
        super().__init__(q.cache, q.runner, q.identity, q.epoch, contract.linear_name,
                         target.scope.ticket, target=target)
        self.work, self.target, self.ops = work, target, q.ops
        self.key, self.operation = work.key, operation
        self.rank, self.resident = row['rank'], work.resident
        self.routed = status['routed']
        self.columns = self.resident.reader
        self.binding, self.preparation = row['binding'], work.preparation
        self.readback = status['readback']
        self.bound = {p.path: (k, p) for k, p in work.entries.items()}
        require(self.step_type is PersistentStep and self.spec.mode == contract.mode
                and self.spec.gain == contract.linear.gain
                and self.bound.keys() == self.modules.keys(), 'SCALE_READER_TARGETS')
        weight = self.spec.mode == 'weight'
        self.changes = _code_changes(status['proposal'], self.readback) if weight else {}
        if weight:
            require(self.changes.keys() == {p + '.weight' for p in self.bound}, 'SCALE_READER_CODE_SCOPE')
        self.constants = (_device_targets(self.bound, self.readback, weight=weight)
                          if self.device.type == 'npu' else None)
        self.session = None
        self.shared_fields = {}
        self.detached_verified = False

    def _active(self):
        w, q = self.work, self.work.linear
        require(w.phase == 'applied' and w.key == self.key and w.operation == self.operation
                and w.device == self.device
                and w.preparation == self.preparation and w.receipt['binding'] == self.binding
                and self.identity['rank'] == w.receipt['rank'] == self.rank
                and w.receipt['name'] == self.key[3] and q.targets[self.key[3]] is self.target
                and self.target.inventory is q
                and q.identity is self.identity and q.epoch == self.identity['boot'] == self.epoch
                and q.runner is self.runner and q.cache is self.cache and q.ops is self.ops
                and not self.cache.revoked, 'SCALE_READER_GENERATION')
        # A standalone W8 rehearsal cannot become a combined run in place.
        r = self.resident
        require(w.resident is r and w.routed == self.routed and r.reader is self.columns,
                'SCALE_READER_ROUTED')
        if self.routed is None:
            require(r.phase == 'idle' and r.binding is r.reader is None, 'SCALE_READER_ROUTED')
            return
        c = self.columns
        require(c is not None and r.phase == 'attached' and r.binding == list(self.routed_key)
                and c.inventory is r.inventory and c.readbacks == self.routed['initial']
                and c.group == c.owner.group == self.routed['group']
                and c.owner.phase == 'applied' and c.owner.operation == self.operation
                and c.owner.identity is self.identity and c.owner.boot == self.epoch
                and c.owner.cache is self.cache and c.owner.runner is self.runner
                and c.owner._review.restart_key == (*self.routed_key, True)
                and c.decision is not None and c.decision == c.owner.ballot
                and c.session is not None and c.session.columns is c and c.session.pins
                and not c.session.first_failure, 'SCALE_READER_ROUTED')

    def begin(self, pins=()):
        self._live()
        self._active()
        require(self.step is None and not self.detached_verified, 'ACTIVE')
        self.check_targets(pins)
        op = getattr(self.ops, self.operator, None)
        bound = [(hook, base) for obj, name, hook, base, _ in pins
                 if obj is self.ops and name == self.operator]
        if self.device.type == 'npu':
            require(self.session is not None and self.session.pins is pins and bound
                    and self.session.thread == get_ident() and self.ops is sys.modules.get('torch_npu')
                    and torch.npu.current_device() == self.device.index, 'SCALE_READER_SESSION')
        require((not bound and _same_op(op, self.qmm)) or
                (len(bound) == 1 and op is bound[0][0] and _same_op(bound[0][1], self.qmm)
                 and getattr(op, '__wrapped__', None) is bound[0][1]), 'SCALE_QMM_OPERATOR')
        self._live_op = op
        self.step = _ScaleStep(self)

    def reader(self, path, module):
        """Check both sides of the call, including unversioned inference storage."""
        self._active()
        key, pin = self.bound[path]
        require(_same_op(getattr(self.ops, self.operator, None), self._live_op)
                and self.cache.pins[key] is self.work.entries[key] is pin
                and module is pin.methods[0] is self.runner.model.get_submodule(path),
                'SCALE_READER_REBOUND')
        checks = []
        for label, tensor, desc in pin.pointers:
            require(getattr(module, label) is tensor and layout(tensor) == desc,
                    'SCALE_READER_LAYOUT')
            name = path + '.' + label
            if self.device.type == 'cpu':
                book = self.readback['codes' if label == 'weight' else 'scales']
                require(bytes_of(tensor) == book[name], 'SCALE_READER_DRIFT_' + label)
            elif label != 'weight':
                # Do not start a drained ACL allocation read in a live forward.
                # Full code and scale digests are checked before attach and after detach.
                require(int(self.ops.get_npu_format(tensor)) == 2, 'SCALE_READER_FORMAT')
                if self.spec.mode == 'weight_scale':
                    checks.append((tensor == self.constants[name]).all())
        if checks:
            require(bool(torch.stack(checks).all().item()), 'SCALE_READER_DRIFT_SCALE')

    def report(self):
        result = super().report()
        mode = self.spec.mode
        reads = {path + '.' + mode: dict(calls=count, valid=self.valid[path], physical=self.rows[path],
                 **_operand(mode, path, self.readback, self.changes))
                 for path, count in self.reads.items()}
        device = self.device.type == 'npu'
        return dict(result, key=list(self.key), operation=self.operation, boot=self.epoch,
                    rank=self.rank, binding=self.binding, preparation=self.preparation,
                    evidence_scope='rank_local_w8_qmm_arguments',
                    cpu_qmm={} if device else reads, npu_qmm=reads if device else {},
                    readback_digest=fingerprint(self.readback), detached_verified=self.detached_verified,
                    restart_required=True, isolation_required=True, restart_authorized=False,
                    release_allowed=False, recovery_proven=False, counts_as_online_clean=False,
                    qualification_granted=False, kernel_call_proven=False,
                    device_consumption_proven=bool(device and self.detached_verified and reads
                                                   and (mode != 'weight' or any(r['changed'] for r in reads.values()))
                                                   and not self.failure and not result['open_step']
                                                   and not result['unobserved']))


class _ScaleSession(ReplicaSession):
    """Use the existing per-replica scheduler, dummy skip and QSA call hooks."""
    def __init__(self, reader):
        self._bound_reader = reader
        self._installed = self._retired = False
        self._hooks = ()
        super().__init__(reader.runner, reader.target, reader.ops, reader.spec, measure=False)
        self.request_detail = False

    def dispatch_type(self, cache, runner, identity, epoch, name, ticket, *, measure, target, current_stream):
        d = self._bound_reader
        require(d.cache is cache and d.runner is runner and d.identity is identity and d.epoch == epoch
                and name == d.key[3] and d.scope.ticket == ticket and target is d.target
                and measure is False and d.session is None, 'SCALE_READER_DISPATCH')
        d.current_stream, d.session = current_stream, self
        return d

    def attach(self):
        d = self.dispatch
        d._active()
        require(not self._installed and self.runner.execute_model == self.module.inventory.execute
                and self.runner.prepare_inputs == self.module.inventory.prepare
                and _same_op(getattr(self.ops, d.operator, None), d.qmm), 'SCALE_READER_ENTRY')
        d.check_targets()
        super().attach()
        self._hooks = tuple(self.pins)
        self._installed = True

    def detach(self):
        if self._installed and not self._retired:
            require(len(self._hooks) == len(self.pins) and all(
                    a is b for a, b in zip(self._hooks, self.pins)), 'SCALE_READER_HOOKS')
        super().detach()
        self._hooks = ()
        self._retired = self._installed

    def verify_detached(self):
        """Under the caller's drain, after W8 detach and before the W4 stop."""
        d = self.dispatch
        require(self._retired and not self.pins and not d.detached_verified and d.step is None
                and self.scope is self.thread is self.frame is None
                and self.runner.execute_model == self.module.inventory.execute
                and self.runner.prepare_inputs == self.module.inventory.prepare
                and _same_op(getattr(self.ops, d.operator, None), d.qmm), 'SCALE_READER_DETACH')
        d._active()
        require(_domain(d.work) == d.device and d.work.verify()['readback'] == d.readback,
                'SCALE_READER_READBACK')
        d.detached_verified = True
        return self.report()


def make_scale_session(work, *, key, operation):
    """Build an unarmed reader. The existing group controller owns admission."""
    return _ScaleSession(LinearScaleReader(work, key=key, operation=operation))

def verify_retired(proof, stopped, *, identity):
    """Bind a local post-detach reader report to the actual applied storage.

    Zero calls are legal on an idle source. They do not certify local consumption.
    This is independent of the routed ballot and the service restart check.
    """
    cpu = identity['hardware'] == 'cpu'
    reads, empty = ('cpu_qmm', 'npu_qmm') if cpu else ('npu_qmm', 'cpu_qmm')
    require(stopped['phase'] == 'stopped' and stopped['stop_verified'] is True
            and proof['detached_verified'] is True and proof['open_step'] is False
            and proof['first_failure'] is None and proof['recovery_required'] is False
            and all(proof[k] == stopped[k] for k in
                    ('rank', 'boot', 'key', 'operation', 'binding', 'preparation'))
            and proof['rank'] == identity['rank'] and proof['boot'] == identity['boot']
            and proof['replica_axis']['engine'] == identity['replica']['engine']
            and proof['readback_digest'] == fingerprint(stopped['readback'])
            and proof['evidence_scope'] == 'rank_local_w8_qmm_arguments'
            and proof['restart_required'] is proof['isolation_required'] is True
            and all(proof[k] is False for k in ('recovery_proven', 'release_allowed',
                'restart_authorized', 'counts_as_online_clean', 'qualification_granted', 'kernel_call_proven')),
            'SCALE_READER_STOP_IDENTITY')
    mode = persistent_spec(stopped['key'][3]).mode
    readback = stopped['readback']
    changes = {}
    if mode == 'weight':
        proposal = stopped['proposal']
        require(stopped['preparation'] == fingerprint([stopped['binding'], stopped['key'],
                                                      stopped['operation'], proposal]),
                'SCALE_READER_CODE_SCOPE')
        changes = _code_changes(proposal, readback)
    paths = {k.removesuffix('.weight') for k in readback['codes']}
    covered = set(proof['physical_reads'])
    require(covered <= paths and sorted(paths - covered) == proof['unobserved']
            and proof[empty] == {} and set(proof[reads]) == {p + '.' + mode for p in covered}
            and proof['readers'] == sum(proof['physical_reads'].values()), 'SCALE_READER_STOP_SCOPE')
    changed = 0
    for path in covered:
        name = path + '.' + mode
        operand = proof[reads][name]
        expected = _operand(mode, path, readback, changes)
        require(all(type(operand[k]) is int for k in ('calls', 'valid', 'physical'))
                and 0 < operand['calls'] <= operand['valid'] <= operand['physical']
                and operand.get('changed') is expected.get('changed')
                and operand == dict(calls=proof['physical_reads'][path], valid=proof['valid_rows'][path],
                                    physical=proof['physical_rows'][path], **expected),
                'SCALE_READER_STOP_OPERAND')
        changed += int(expected.get('changed', True))
    require(proof['device_consumption_proven'] is (not cpu and changed > 0 and paths == covered),
            'SCALE_READER_STOP_SCOPE')
    return dict(rank=identity['rank'], calls=proof['readers'], observed=len(covered),
                missing=sorted(paths-covered), device=not cpu, evidence=fingerprint(proof),
                **({'changed_operands': changed} if mode == 'weight' else {}))
