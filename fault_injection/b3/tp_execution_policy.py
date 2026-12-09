"""TP2 no-DBO path guard, agreed by all ranks before the TP operation."""
import importlib
import inspect
from .execution_policy import event

UBATCH_SHA='051e3557e1d133c55733d454d9bbcc54d1d6f16970b2852f232fd75c7f5f71ed'

def initialize(r):
    if r.model_device.type=='cpu':return
    cfg=getattr(getattr(r.runner,'vllm_config',None),'parallel_config',None)
    enabled=getattr(cfg,'enable_dbo',None)
    if enabled is not False:raise ValueError('B3_TP_DBO_DISABLED_REQUIRED')
    try:module=importlib.import_module('vllm.v1.worker.ubatching')
    except ModuleNotFoundError as error:
        if error.name not in ('vllm.v1.worker.ubatching',):raise
        from .stack import SOURCES
        import vllm.distributed.parallel_state as ps
        if r._source_sha(ps.__file__)!=SOURCES['tp.parallel_state']:raise ValueError('B3_TP_UBATCH_STATE_UNPROVEN')
        module=None
    if module is not None:
        sha=r._source_sha(module.__file__)
        # Old reviewed TP sources do not call the new DBO helpers. Even there,
        # a present context must be empty; new TP sources require this reviewed helper.
        import vllm.distributed.parallel_state as ps
        from .stack import SOURCES
        if r._source_sha(ps.__file__)!=SOURCES['tp.parallel_state'] and sha!=UBATCH_SHA:
            raise ValueError('B3_TP_UBATCH_SOURCE_UNREVIEWED')
        contexts=getattr(module,'_THREAD_ID_TO_CONTEXT',None)
        if not isinstance(contexts,dict) or contexts:raise ValueError('B3_TP_UBATCH_CONTEXT_PRESENT')
    r.tp_ubatch_module=module;r.tp_dbo_config=cfg;r.tp_policy_sequence=0
    r.tp_no_dbo_startup=dict(enable_dbo=False,context_count=0,source_sha256=r._source_sha(module.__file__) if module else None)


def reason(r):
    if getattr(r.tp_dbo_config,'enable_dbo',None) is not False:return 'B3_TP_DBO_ENABLED'
    module=r.tp_ubatch_module
    if module is not None:
        contexts=getattr(module,'_THREAD_ID_TO_CONTEXT',None)
        if not isinstance(contexts,dict) or contexts:return 'B3_TP_UBATCH_CONTEXT_PRESENT'
    return None


def check_call(r):
    if r.model_device.type=='cpu' or not r.in_step:return
    r.tp_policy_sequence+=1
    local=reason(r)
    rows=r.group.checked_replies(r.exchange(dict(rank=r.rank,members=r.group.members,
        sequence=r.tp_policy_sequence,owner=r.owner,frame=r.sequence,reason=local)),sequence=r.tp_policy_sequence,owner=r.owner)
    if any(row.get('reason') or row.get('frame')!=r.sequence for row in rows):
        event(r,'TP_FRAME_REFUSED',rank_reasons=[dict(rank=x['rank'],reason=x.get('reason')) for x in rows])
        # No legitimate TP result exists before executing the collective.
        # Both ranks leave at this shared boundary; never fake a return or replay.
        raise ValueError('B3_TP_UBATCH_FRAME_REFUSED')
