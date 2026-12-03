"""Contain measurement errors at hook boundaries; never replay model operators."""
from ._vendor.effect_raw_observer import ModelEffectObserver

MAXIMUM_BYTES = 128 * 1024 * 1024


class SafeObserver(ModelEffectObserver):
    def __init__(self, runner, *, owner, rank, maximum_bytes=MAXIMUM_BYTES):
        if type(maximum_bytes) is not int or not 0 < maximum_bytes <= MAXIMUM_BYTES:
            raise ValueError('EFFECT_RAM_BUDGET_INVALID')
        super().__init__(runner, owner=owner, rank=rank, maximum_bytes=maximum_bytes)
        self.first_failure = None

    def _failure(self, boundary, error):
        if self.first_failure is None:
            self.first_failure = dict(boundary=boundary, type=type(error).__name__, reason=str(error),
                                      rank=self.rank, owner=self.owner, phase=self.phase)

    def _hook(self, boundary, function, module, args, output):
        if self.first_failure is not None:
            return None  # Forward-hook convention: leave the original output intact.
        try:
            return function(module, args, output)
        except Exception as error:
            self._failure(boundary, error)
            return None

    def hidden(self, module, args, output):
        return self._hook('hidden', super().hidden, module, args, output)

    def logits(self, module, args, output):
        return self._hook('logits', super().logits, module, args, output)

    def sample(self, module, args, output):
        return self._hook('sample', super().sample, module, args, output)

    def end(self):
        if self.first_failure is None:
            try:
                return dict(status='MEASUREMENT_PHASE_COMPLETE', phase=super().end())
            except Exception as error:
                self._failure('phase_end', error)
        self.pending = None
        self.phase = None
        return dict(status='MEASUREMENT_FAILED', failure=dict(self.first_failure))

    def close(self):
        errors = []
        remaining = []
        for handle in reversed(self.hooks):
            try:
                handle.remove()
            except Exception as error:
                errors.append(dict(type=type(error).__name__, reason=str(error)))
                remaining.append(handle)
        self.hooks = []
        self.pending = None
        self.phase = None
        # Clear tensors even if removing one observer hook fails.
        self.statistics.saved.clear()
        self.statistics.bytes = 0
        result = super().close()
        self.hooks = list(reversed(remaining))
        result.update(measurement_failure=self.first_failure, hook_removal_errors=errors,
                      cleanup_complete=not errors)
        return result
