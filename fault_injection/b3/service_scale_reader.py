"""CPU-only W8 QMM call evidence for an already applied row 21 restart plan.

Reads the active binding. Does not write scales, install a hook, issue a grant
or change the original restart/readback record. A caller running a real QSA
frame owns the step and any surrounding hooks.
"""
from .environment import fingerprint
from .service_expert_scale_write import SCALE_NAME
from .service_projection_binding import layout
from .service_projection_dispatch import BoundDispatch
from .service_projection_events import ProductionStep, require
from .service_projection_snapshots import PersistentStep
from .service_reload_evidence import bytes_of
from .service_scale_restart import LinearScaleRestart


def _same_op(actual, expected):
    return actual is expected or (
        getattr(actual, '__func__', None) is not None
        and actual.__func__ is getattr(expected, '__func__', None)
        and actual.__self__ is expected.__self__)


class _ScaleStep(ProductionStep):
    """Use the existing persistent call path with a read-only restart witness."""
    units = ('persistent_scale',)
    retain_input = True
    _transform = PersistentStep._transform
    _statistics = PersistentStep._statistics

    def __init__(self, reader):
        self.lease = reader
        super().__init__(reader.spec, reader.modules)

    def _deliver(self, packet, rows, obj, op, args, kwargs):
        require(_same_op(op, self.lease.qmm), 'SCALE_QMM_OPERATOR')
        # ProductionStep already matched the actual x1, x2, scale and
        # pertoken_scale. PersistentStep brackets exactly one invocation.
        return PersistentStep._deliver(self, packet, rows, obj, op, args, kwargs)


class LinearScaleReader(BoundDispatch):
    """One rank, one activation. Use begin/produce/consume/end as for QSA.

    Only completed steps contribute to the report. The FP32 derivative is
    checked for integrity but is not claimed as the QMM's BF16 argument.
    """
    def __init__(self, work, *, key, operation):
        require(type(work) is LinearScaleRestart and work.phase == 'applied'
                and type(key) in (tuple, list) and tuple(key) == work.key and type(key[2]) is int
                and key[3] == SCALE_NAME and type(operation) is str and operation == work.operation,
                'SCALE_READER_ACTIVATION')
        q = work.linear
        target = q.targets[SCALE_NAME]
        row = work.receipt
        require(row['qsa']['ticket'] == target.scope.ticket and q.identity['boot'] == row['boot']
                and q.identity['rank'] == row['rank'] and q.identity['hardware'] == 'cpu'
                and work.written == work.attempted == len(row['fields'])
                and all(t.device.type == 'cpu' for p in work.entries.values()
                        for _, t, _ in p.pointers), 'SCALE_READER_SCOPE')
        self.operator = q.cache.producer_binding['framework']['consumer']
        self.qmm = getattr(q.ops, self.operator, None)
        require(callable(self.qmm) and not hasattr(self.qmm, '_d032_v2'), 'SCALE_QMM_OPERATOR')
        status = work.verify()
        super().__init__(q.cache, q.runner, q.identity, q.epoch, SCALE_NAME,
                         target.scope.ticket, target=target)
        self.work, self.target, self.ops = work, target, q.ops
        self.key, self.operation = work.key, operation
        self.rank, self.resident = row['rank'], work.resident
        self.routed = status['routed']
        self.binding, self.preparation = row['binding'], work.preparation
        self.readback = status['readback']
        self.bound = {p.path: (k, p) for k, p in work.entries.items()}
        require(self.step_type is PersistentStep and self.spec.mode == 'weight_scale'
                and self.bound.keys() == self.modules.keys(), 'SCALE_READER_TARGETS')

    def _active(self):
        w, q = self.work, self.work.linear
        require(w.phase == 'applied' and w.key == self.key and w.operation == self.operation
                and w.preparation == self.preparation and w.receipt['binding'] == self.binding
                and self.identity['rank'] == w.receipt['rank'] == self.rank
                and q.targets[SCALE_NAME] is self.target and self.target.inventory is q
                and q.identity is self.identity and q.epoch == self.identity['boot'] == self.epoch
                and q.runner is self.runner and q.cache is self.cache and q.ops is self.ops
                and not self.cache.revoked, 'SCALE_READER_GENERATION')
        # A standalone W8 rehearsal cannot become a combined run in place.
        r = self.resident
        require(w.resident is r and w.routed == self.routed and (
                self.routed is None and r.phase == 'idle' and r.binding is None or
                self.routed is not None and r.phase == 'attached' and r.binding == list(self.key)
                and r.reader.owner.group == self.routed['group']
                and r.reader.owner.operation == self.operation), 'SCALE_READER_ROUTED')

    def begin(self, pins=()):
        self._live()
        self._active()
        require(self.step is None, 'ACTIVE')
        self.check_targets(pins)
        op = getattr(self.ops, self.operator, None)
        bound = [(hook, base) for obj, name, hook, base, _ in pins
                 if obj is self.ops and name == self.operator]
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
        for label, tensor, desc in pin.pointers:
            require(getattr(module, label) is tensor and layout(tensor) == desc,
                    'SCALE_READER_LAYOUT')
            book = self.readback['codes' if label == 'weight' else 'scales']
            require(bytes_of(tensor) == book[path + '.' + label], 'SCALE_READER_DRIFT_' + label)

    def report(self):
        result = super().report()
        reads = {path + '.weight_scale': dict(calls=count, valid=self.valid[path],
                 physical=self.rows[path], sha256=self.readback['scales'][path + '.weight_scale']['sha256'])
                 for path, count in self.reads.items()}
        return dict(result, key=list(self.key), operation=self.operation, boot=self.epoch,
                    rank=self.rank, binding=self.binding, preparation=self.preparation,
                    cpu_qmm=reads, readback_digest=fingerprint(self.readback),
                    restart_required=True, isolation_required=True, restart_authorized=False,
                    release_allowed=False, recovery_proven=False, counts_as_online_clean=False,
                    qualification_granted=False, device_consumption_proven=False)
