"""Replay a coordinator trace using the installed per-engine evidence gates.

All sequence numbers refer to a single ordered coordinator event stream. They
are not timestamps from different machines. This module never issues commands.
"""
from dcatpfi_tools.service_transition_evidence import ReplicaReceipts
from dcatpfi_tools.service_replica_checks import NativeReceipts


def require(ok, error):
    if not ok:
        raise ValueError(error)


def cycle(ctx, census, engine_boots, trace, *, outcome, client=None):
    """Review a complete transaction. Incomplete/uncertain histories fail closed."""
    require(outcome=='applied' or ctx.action=='enable' and outcome in ('no_write','rolled_back'),
            'OUTCOME')
    stages = ('reserve','drained',outcome,'release_ready','resume','verified','reopen')
    require(set(trace)=={'ingress',*stages},'PHASE_SET')
    if client is None:
        receipts = ReplicaReceipts(ctx, census, engine_boots, trace['ingress'])
    else:
        receipts = NativeReceipts(ctx, census, engine_boots, trace['ingress'], client)
    for phase in stages:
        if client is not None and phase in ('drained', 'resume'):
            receipts.accept(phase, trace[phase], broadcast=client.get(phase))
        else:
            receipts.accept(phase, trace[phase])
    return dict(action=ctx.action,outcome=outcome,engines=2,workers=len(ctx.ranks),apis=len(census['apis']),
                resume_allowed=False,qualification_granted=False,offline=True)


def visual_cycle(ctx, census, engine_boots, trace, *, outcome, model, name, client=None):
    """Additionally check both local image caches. Never infer this from a KV reset.

    Encoder snapshots are attached to the same drain and terminal scheduler and worker
    receipts already checked by cycle. No separate cache RPC is performed here.
    """
    from fault_injection.b3.service_catalogue import PATCH_NAMES
    from dcatpfi_tools.service_replica_cache import encoder, receivers, renderers

    require(name in PATCH_NAMES and model in ('q4','v41') and outcome in ('applied','rolled_back'),
            'ENCODER_SCOPE')
    result=cycle(ctx,census,engine_boots,trace,outcome=outcome,client=client)
    if result['apis'] == 1 and 'profile' not in census:
        # Historical single-API records carried the profile on both engine events.
        census = dict(census, profile=model)
    require(census['profile'] == model, 'VISUAL_DEPLOYMENT')
    encoder(census, trace['drained'], name, invalidated=False)
    checked = encoder(census, trace[outcome], name, invalidated=True)
    cleared = []
    if result['apis'] == 2:
        receivers(trace[outcome])
        cleared, last = renderers(ctx, census, trace['ingress'], trace['reopen'].get('renderer'), name,
                                  after=max(e['reply'] for e in trace[outcome]))
        require(last < min(e['send'] for e in trace['release_ready']), 'RENDERER_SCOPE')
    return dict(result,encoder_workers=checked,model=model,name=name,
                renderer_invalidations=cleared,processor_reset_proven=len(cleared)==result['apis'],
                device_execution_proven=False)
