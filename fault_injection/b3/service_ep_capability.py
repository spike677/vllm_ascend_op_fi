"""Pre-attach checks for the EP reader's native V2 frame and DP collectives.

The source hashes are optional provenance. These checks grant no permission,
prove no dispatch and replace neither the live read edges nor the undo checks.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
import sys
from threading import get_ident

from .service_profiles import group_members
from .service_projection_events import require
from .service_qsa_input import observe_source
from .service_qsa_replicas import RUNNERS, runner_call


_GROUP = 'vllm.distributed.parallel_state'
_PAIR = ContextVar('ep_attaching_pair', default=None)


@contextmanager
def paired_activation(qsa, expert, key):
    """Allow exactly the controller's current pair to share the native runner.

    This context only spans synchronous attach. Never infer a trusted wrapper
    from its Python name, __wrapped__ attribute or a process-wide task flag.
    """
    require(_PAIR.get() is None and type(key) is tuple and len(key)==4, 'EP_PAIR_NESTED')
    token = _PAIR.set((qsa, expert, key, get_ident()))
    try:
        yield
    finally:
        _PAIR.reset(token)


def _runner_methods(session):
    from .service_expert_binding import GroupedBinding
    from .service_qsa_replicas import ProducerBinding, Session

    runner = session.runner
    names = ('execute_model', 'prepare_inputs')
    active = _PAIR.get()
    if active is None:
        return tuple(getattr(runner, name, None) for name in names)
    qsa, expert, key, thread = active
    identity = session.inv.identity
    require(thread==get_ident() and type(qsa) is ProducerBinding and type(expert) is GroupedBinding
            and qsa.key==expert.key==key and key[0]==identity['replica']['run'] and key[1]
            and type(key[2]) is int and key[2]==qsa.generation==expert.generation>0
            and key[3]==qsa.target.scope.name==expert.target.scope.name
            and qsa.owns_target(runner) and expert.owns_target(runner)
            and expert.live is session and session.module is expert.target
            and expert.target.inventory is session.inv and type(qsa.live) is Session
            and qsa.matches() and qsa.live.thread is qsa.live.pending is qsa.live.frame is None,
            'EP_PAIR_GENERATION')
    inv = qsa.target.inventory
    require(inv.identity==identity and inv.cache is session.inv.cache
            and inv.epoch==session.inv.epoch==identity['boot']
            and inv.ops is session.inv.ops is qsa.ops is expert.ops is session.ops,
            'EP_PAIR_INVENTORY')
    originals = inv.execute, inv.prepare
    pinned = [(k, hook, native) for obj,k,hook,native,_ in qsa.live.pins if obj is runner]
    require(tuple(k for k,_,_ in pinned)==names and all(
        inspect.isfunction(hook) and hook is getattr(runner,k) and getattr(hook,'_d032_v2',None) is True
        and getattr(hook,'__wrapped__',None) is native and native == original
        for (k,hook,native),original in zip(pinned, originals, strict=True)), 'EP_PAIR_PIN')
    for (_,hook,native),handler in zip(pinned,(qsa.live.execute,qsa.live.prepare),strict=True):
        closure=inspect.getclosurevars(hook).nonlocals
        require(closure.get('base') is native and closure.get('call')==handler, 'EP_PAIR_CALL')
    return originals


def _call(owner, method, parameters, reason):
    """Extra optional arguments are harmless. Required additions are not."""
    signature=runner_call(owner,method,parameters,reason)
    try:
        signature.bind(*(None for _ in parameters))
    except TypeError:
        raise ValueError(reason) from None
    return signature


def _check_runner(session, modules):
    ascend, base = (getattr(m, name, None) for m, (_,name,_) in zip(modules,RUNNERS,strict=True))
    runner = session.runner
    require(type(runner) is ascend and getattr(ascend,'__bases__',())[:1]==(base,),
            'EP_RUNNER_CLASS')
    execute, prepare = _runner_methods(session)
    for method, owner, label in ((execute,ascend,'execute_model'), (prepare,ascend,'prepare_inputs')):
        require(callable(method) and getattr(method,'__func__',None) is getattr(owner,label,None)
                and not getattr(method,'_d032_v2',False), 'EP_RUNNER_OWNER')
    require(execute.__module__==modules[0].__name__, 'EP_RUNNER_MODULE')
    upstream = getattr(base,'execute_model',None)
    require(callable(upstream) and getattr(upstream,'__module__',None)==modules[1].__name__,
            'EP_RUNNER_MODULE')
    # frame_for reads this actual base method's live locals, not those of
    # torch.inference_mode or the Ascend caller. It still checks every call.
    fn = inspect.unwrap(upstream)
    require(inspect.isfunction(fn) and fn.__globals__.get('__name__')==modules[1].__name__
            and fn.__code__.co_name=='execute_model'
            and {'self','scheduler_output','dummy_run','is_profile','input_batch'} <=
                set(fn.__code__.co_varnames + fn.__code__.co_cellvars), 'EP_RUNNER_FRAME')
    for method in (execute,upstream.__get__(runner,type(runner))):
        sig=_call(runner,method,('scheduler_output',),'EP_RUNNER_SCHEDULE')
        require(all(k in sig.parameters and sig.parameters[k].default is False and
                    sig.parameters[k].kind is not inspect.Parameter.POSITIONAL_ONLY
                    for k in ('dummy_run','is_profile')), 'EP_RUNNER_FLAGS')
    _call(runner,prepare,('scheduler_output','batch_req_state','batch_desc','num_active_loras'),
          'EP_RUNNER_PREPARE')
    require(type(getattr(getattr(runner,'req_states',None),'req_id_to_index',None)) is dict,
            'EP_RUNNER_REQUESTS')


def _check_groups(session, module):
    identity = session.inv.identity
    group = identity['replica']
    rank = identity['rank']
    require(session.group==group and type(rank) is int and type(group['engine']) is int
            and rank==group['rank'] and group['tp']==identity['tp']
            and group['ep']==identity['ep'] and set(group['ep'])==set(group['world'])
            and len(group['tp'])*len(group['dp'])==len(group['world'])
            and set(group['tp']) & set(group['dp']) == {rank}
            and set(group['tp']+group['dp'])<=set(group['world']), 'EP_BINDING_GROUP')
    for axis in ('world','tp','dp','ep'):
        get=getattr(module,'get_'+axis+'_group',None)
        require(callable(get) and not inspect.iscoroutinefunction(get), 'EP_GROUP_GETTER')
        current=get()
        size=len(group[axis])
        require(type(current) is getattr(module,'GroupCoordinator',None)
                and type(current.rank) is int and current.rank==rank
                and type(current.world_size) is int and current.world_size==size
                and group_members(current,rank,size)==group[axis], 'EP_GROUP_MEMBERS')
        if axis=='dp':
            require(current is session.dp is session.site.module.moe_config.dp_group
                    and current.rank_in_group==group['engine'], 'EP_DP_OWNER')
    for name in ('all_gather','reduce_scatter'):
        method=getattr(session.dp,name,None)
        require(callable(method) and not getattr(method,'_d032_v2',False),
                'D032_BUSY EP_DP_COLLECTIVE '+name)
        require(getattr(method,'__func__',None) is getattr(type(session.dp),name,None),
                'EP_DP_COLLECTIVE '+name)
        _call(session.dp,method,('input_','dim'),'EP_DP_SIGNATURE')


def ep_reader_stack(session, *, evidence=None):
    """Check only this Worker. No forward, collective, device copy or hook."""
    names = (_GROUP, *(entry[0] for entry in RUNNERS))
    modules = [sys.modules.get(name) for name in names]
    require(all(getattr(module,'__name__',None)==name for module,name in zip(modules,names,strict=True)),
            'EP_READER_MODULE')
    require(not session.pins and session.site.fused and session.inv.runner is session.runner
            and session.inv.epoch==session.inv.identity['boot'], 'EP_READER_STACK')
    _check_groups(session,modules[0])
    _check_runner(session,modules[1:])
    if evidence is not None:
        from dcatpfi_tools.service_ep_observer import MODULES
        for module,name in zip(modules,names,strict=True):
            observe_source(module,name,(MODULES[name],),evidence)
    return True
