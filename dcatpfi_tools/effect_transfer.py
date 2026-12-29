"""Guard native KV handoff independently of optional transfer telemetry."""
import hashlib
import inspect

from .effect_distribution import require
from .effects.runtime import Boundary
from .effects.transfer_audit import config, label, loaded

_GUARDS = ('_pending_load_kwargs', '_has_pending_transfers', '_held_results',
           '_last_taken', '_last_taker', '_poll_error')
_ABSENT = object()


def _adapters(root):
    # Ascend's Mamba/C8 wrappers forward *args, **kwargs through _connector.
    # Follow the actual adapter, never the MultiConnector audit children.
    chain = []
    while root is not None:
        require(len(chain) < 8 and all(root is not item for item in chain),
                'EFFECT_CONNECTOR_DRIFT')
        chain.append(root)
        # Guard discovery must also work when an inner adapter has no
        # observable pre/post pair. A single wrapper link is an owner link.
        root = getattr(root, '_connector', None)
    return chain


class Transfers:
    """Observe one native read, never poll, finalize or drain on behalf of vLLM."""

    def __init__(self, hook, cfg):
        self.hook = hook
        self.warnings = set()
        self.config = config(cfg, self.warnings)
        self.adapter = getattr(hook.runner, 'kv_connector', None)
        self.chain = _adapters(self.adapter)
        # Older adapters lack queue state. Pin fields present at preparation
        # so a disappearing or unreadable guard cannot be mistaken for idle.
        self.known = [{k for k in _GUARDS if inspect.getattr_static(a, k, _ABSENT) is not _ABSENT}
                      for a in self.chain]
        a = self.chain[-1] if self.chain else None
        self.connector = getattr(a, 'kv_connector', None)
        self.open = self.deferred = self.in_poll = 0
        self.completed = self.errors = 0
        self.sent = self.received = self.failed = self.unlisted = 0
        self.receivers = {}
        self.collect_native = self.observed = False
        self.missing = 'connector'
        if self.connector is None:
            return

        # Polling has its own matched entry/finally, even when the adapter
        # cannot expose a complete forward pair.
        try:
            if callable(getattr(a, '_get_transfer_results', None)):
                hook.methods.append((Boundary(a, '_get_transfer_results'), self.collect))
                self.collect_native = True
        except Exception:
            self.warnings.add('transfer_results')

        # Stage complete pairs only. Missing lifecycle callbacks do not
        # disable native safety checks on the adapter or its wrappers.
        self.missing = 'forward_boundary'
        try:
            start = Boundary(a, 'pre_forward')
            self.post_method = Boundary(a, 'post_forward', set())
            methods = [(start, self.start), (self.post_method, self.post)]
            if 'defer_finalize' in self.post_method.signature.parameters:
                self.missing = 'finalize_step'
                methods.append((Boundary(a, 'finalize_step'), self.finish))
        except (AttributeError, TypeError, ValueError):
            return
        hook.methods.extend(methods)
        self.observed = True
        self.missing = None

    def same(self):
        try:
            if getattr(self.hook.runner, 'kv_connector', None) is not self.adapter:
                return False
            for outer, inner in zip(self.chain, self.chain[1:]):
                if getattr(outer, '_connector', None) is not inner:
                    return False
            return not self.chain or (
                getattr(self.chain[-1], '_connector', None) is None
                and getattr(self.chain[-1], 'kv_connector', None) is self.connector)
        except Exception:
            return False

    def _status(self):
        """Hard guards. Always callable from report, even during a failed clean."""
        if not self.same():
            return True, 'EFFECT_CONNECTOR_DRIFT'
        pending = bool(self.open or self.deferred or self.in_poll)
        try:
            for a, known in zip(self.chain, self.known, strict=True):
                def read(key, default=None):
                    return getattr(a, key) if key in known else getattr(a, key, default)

                if read('_poll_error') is not None:
                    return True, 'EFFECT_TRANSFER_ERROR'
                pending |= (read('_pending_load_kwargs') is not None
                            or bool(read('_has_pending_transfers'))
                            or bool(read('_held_results'))
                            or bool(read('_last_taken', 0) < read('_last_taker', 0)))
        except Exception:
            return True, 'EFFECT_TRANSFER_STATE'
        return (pending if pending or self.observed else None), None

    def busy(self):
        return self._status()[0]

    def check_idle(self):
        pending, error = self._status()
        require(error is None, error)
        require(not pending, 'EFFECT_TRANSFER_PENDING')

    def report(self):
        pending, error = self._status()
        details = loaded(self.connector, self.warnings)
        return dict(config=self.config, adapter=label(self.adapter), worker=label(self.connector),
                    lifecycle='observed' if self.observed and self.completed else 'unverified',
                    missing=self.missing, finalized_steps=self.completed, deferred=bool(self.deferred),
                    pending=pending, guard_error=error, errors=self.errors,
                    audit='observed' if self.completed and not self.warnings else 'unverified',
                    warnings=sorted(self.warnings), loaded=details,
                    finished_receiving=self.received, finished_sending=self.sent,
                    failed_receiving=self.failed, completion_ids=dict(self.receivers),
                    unlisted_completions=self.unlisted, remote_read_verified=False)

    def _audit(self, result):
        # Observation failures may reduce evidence, never block stop or set
        # a sampling error. Keep the real native return value untouched.
        try:
            self.record(result)
        except Exception:
            self.errors += 1
            self.warnings.add('transfer_results')

    def record(self, result):
        def ids(key):
            value = getattr(result, key, _ABSENT)
            if value is None:
                return ()
            if not isinstance(value, (set, frozenset, tuple, list, dict)):
                self.warnings.add(key)
                return ()
            return value

        received = ids('finished_recving')
        sent = ids('finished_sending')
        failed = ids('failed_recving')
        self.received += len(received)
        self.sent += len(sent)
        self.failed += len(failed)
        for name in received:
            if not isinstance(name, str):
                self.unlisted += 1
                continue
            key = hashlib.sha256(name.encode()).hexdigest()[:24]
            if key not in self.receivers and len(self.receivers) >= 16:
                self.unlisted += 1
            else:
                self.receivers[key] = self.receivers.get(key, 0) + 1

    def collect(self, base, *args, **kwargs):
        with self.hook.lock:
            self.in_poll += 1
        try:
            result = base(*args, **kwargs)
            with self.hook.lock:
                self._audit(result)
            return result
        finally:
            with self.hook.lock:
                self.in_poll -= 1

    def start(self, base, *args, **kwargs):
        with self.hook.lock:
            if self.hook.bound():
                self.open += 1
        return base(*args, **kwargs)

    def post(self, base, *args, **kwargs):
        result = base(*args, **kwargs)
        with self.hook.lock:
            if not self.open:
                return result
            try:
                call = self.post_method.bind(*args, **kwargs)
                call.apply_defaults()
                defer = bool(call.arguments.get('defer_finalize', False))
            except Exception:
                # Unknown ownership is a hard barrier. Leave this step open.
                self.warnings.add('forward_boundary')
                return result
            self.open -= 1
            if defer:
                self.deferred += 1
            elif result is not None:
                self.completed += 1
            if not self.collect_native and result is not None:
                self._audit(result)
        return result

    def finish(self, base, *args, **kwargs):
        result = base(*args, **kwargs)
        with self.hook.lock:
            if self.deferred:
                self.deferred -= 1
                self.completed += 1
        return result
