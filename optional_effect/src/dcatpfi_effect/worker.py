"""Optional trusted RPC. No registration in the product's ordinary CLI/RPC."""
from dataclasses import dataclass

ATTRIBUTE = '_dcatpfi_optional_effect'


@dataclass
class State:
    authority: object
    runner: object
    model: object
    owner: str
    observer: object


def _authorize(worker, operator):
    from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for
    authority = authority_for(worker)
    if (authority is None or type(operator) is not str or not operator
            or authority.authorize_operator(operator, 'optional_effect_measurement') is not True):
        raise PermissionError('EFFECT_TRUSTED_DEPLOYMENT_OPERATOR_REQUIRED')
    return authority


def control(worker, *, operator, owner, action, options=None):
    authority = _authorize(worker, operator)
    if type(owner) is not str or not 1 <= len(owner) <= 128:
        raise ValueError('EFFECT_OWNER_REQUIRED')
    options = {} if options is None else options
    if type(options) is not dict:
        raise ValueError('EFFECT_OPTIONS_OBJECT_REQUIRED')
    state = getattr(worker, ATTRIBUTE, None)
    if state is not None and (type(state) is not State or state.authority is not authority
            or state.owner != owner or state.runner is not worker.model_runner
            or state.model is not worker.model_runner.model):
        raise RuntimeError('EFFECT_OWNER_OR_MODEL_CHANGED')
    if action == 'install':
        if state is not None or options:
            raise ValueError('EFFECT_ALREADY_INSTALLED_OR_OPTIONS_INVALID')
        # Lazy imports: neither importing the package nor ordinary product use
        # imports an observer or framework model class.
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from .observer import SafeObserver
        runner = worker.model_runner
        targets = [(n,m) for n,m in runner.model.named_modules() if isinstance(m, LogitsProcessor)]
        if len(targets) != 1 or not callable(getattr(getattr(runner, 'sampler', None), 'register_forward_hook', None)):
            raise ValueError('EFFECT_LOGITS_OR_SAMPLER_TARGET_UNPROVEN')
        observer = SafeObserver(runner, owner=owner, rank=worker.rank)
        observer.install(runner.model, targets[0][1], runner.sampler)
        setattr(worker, ATTRIBUTE, State(authority, runner, runner.model, owner, observer))
        return dict(rank=worker.rank, owner=owner, status='MEASUREMENT_INSTALLED',
                    maximum_bytes=observer.statistics.maximum_bytes, logits_site=targets[0][0])
    if action == 'suspend':
        if options:
            raise ValueError('EFFECT_SUSPEND_OPTIONS_INVALID')
        if state is not None:
            state.observer.phase = None
            state.observer.pending = None
        return dict(rank=worker.rank,owner=owner,status='MEASUREMENT_SUSPENDED')
    if action == 'close':
        if options:
            raise ValueError('EFFECT_CLOSE_OPTIONS_INVALID')
        if state is None:
            return dict(rank=worker.rank, owner=owner, status='MEASUREMENT_ABSENT', retained_tensor_bytes=0)
        result = state.observer.close()
        if result['cleanup_complete']:
            delattr(worker, ATTRIBUTE)
        return result
    if state is None:
        raise ValueError('EFFECT_OBSERVER_NOT_INSTALLED')
    if action == 'begin':
        if (set(options) != {'phase','teacher_forcing'} or type(options['teacher_forcing']) is not bool
                or options['phase'] not in ('baseline','repeat1','fault','fault_tf','off','health')
                or options['teacher_forcing'] != (options['phase'] == 'fault_tf')):
            raise ValueError('EFFECT_PHASE_CONTRACT_INVALID')
        state.observer.begin(**options)
        return dict(rank=worker.rank, owner=owner, status='MEASUREMENT_PHASE_STARTED', phase=options['phase'])
    if action == 'end' and not options:
        return dict(rank=worker.rank, owner=owner, **state.observer.end())
    raise ValueError('EFFECT_ACTION_OR_OPTIONS_UNKNOWN')


class EffectWorkerExtension:
    """Compose into the deployment-owned Worker only for an explicit measurement."""
    def dcatpfi_effect_control(self, *, operator, owner, action, options=None):
        # RPC errors remain structured control replies, never model-step raises.
        try:
            return dict(ok=True, result=control(self, operator=operator, owner=owner, action=action, options=options))
        except Exception as error:
            return dict(ok=False, rank=self.rank, owner=owner,
                        error=dict(type=type(error).__name__, code=str(error)))
