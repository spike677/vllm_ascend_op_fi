"""Owner-local model failure evidence; control actions keep their own contract.

These decorators are used only by the reviewed qwen38 product providers. A
successful restore does not erase the original model failure or grant a pass.
Group settlement and readiness remain the trusted host's responsibility.
"""
from contextlib import contextmanager
from functools import wraps
from fault_injection.failure_boundary import BoundaryState, current


def provider_action(callback):
    @wraps(callback)
    def wrapped(self, action, settings, *, owner, generation):
        state = getattr(self, '_model_failure_state', None)
        if state is None and action == 'prepare':
            state = BoundaryState(owner, generation, self.identity['rank'], writes_accounted=True)
            self._model_failure_state = state
        if state is None:
            return callback(self, action, settings, owner=owner, generation=generation)
        if (state.owner, state.generation) != (owner, generation):
            raise ValueError('MODEL_FAILURE_SCOPE_OWNER_GENERATION_MISMATCH')
        with state.active():
            # No catch here: prepare/check/enable/disable are control-plane
            # actions and already have structured Runtime refusals.
            return callback(self, action, settings, owner=owner, generation=generation)
    return wrapped


def provider_query(callback):
    @wraps(callback)
    def wrapped(self, *args, **kwargs):
        result = callback(self, *args, **kwargs)
        state = getattr(self, '_model_failure_state', None)
        if state is not None:
            result['model_failure'] = state.snapshot()
            if state.first_failure is not None:
                result['item_status'] = 'FAILED'
                result['replay_failed'] = result.get('enabled') is True
        return result
    return wrapped


@contextmanager
def model_step(provider):
    state = getattr(provider, '_model_failure_state', None)
    if state is None:
        yield
    else:
        with state.active():
            try:
                yield
            except Exception as error:
                # The caller has no complete model result at this point.
                # Keep the exception; inventing one could desynchronize ranks.
                state.fail(error, 'model_step_without_result', resumable=False)
                raise


@contextmanager
def after_real_result(boundary='operator_post'):
    """Use only around proof work AFTER the actual operator result exists.

    The caller must return that already computed result outside this block.
    Never enclose the real operator invocation or a collective in this helper.
    """
    try:
        yield
    except Exception as error:
        state = current()
        if state is None or boundary == 'collective':
            if state is not None:
                state.fail(error, boundary, resumable=False)
            raise
        state.fail(error, boundary, resumable=True)
