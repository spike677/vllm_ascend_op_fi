"""Evidence gates for an existing SchedulerControl. These functions do not call a service."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Transition:
    service: str
    generation: int
    owner: str
    ranks: tuple
    prefix: bool
    affects_cache: bool
    external: bool
    action: str

    def __post_init__(self):
        if (type(self.service) is not str or not self.service or type(self.owner) is not str or not self.owner
                or type(self.generation) is not int or self.generation < 1
                or self.action not in ('enable','disable')
                or type(self.ranks) is not tuple or not self.ranks or len(self.ranks)!=len(set(self.ranks))
                or any(type(r) is not int or r<0 for r in self.ranks)):
            raise ValueError('INCOMPLETE_CONTROL_IDENTITY')
        if any(type(v) is not bool for v in (self.prefix,self.affects_cache,self.external)):
            raise ValueError('CACHE_CONFIGURATION_UNKNOWN')
        if self.external and self.affects_cache:
            raise ValueError('EXTERNAL_KV_ISOLATION_UNPROVEN')

    def stamp(self):
        return dict(service=self.service, generation=self.generation, owner=self.owner, action=self.action)

    @property
    def invalidate(self):
        return self.prefix and self.affects_cache


def _check(value,reason):
    if not value:
        raise ValueError(reason)


def _stamp(ctx,item):
    _check(isinstance(item,dict) and all(type(item.get(k)) is type(v) and item[k]==v
                                          for k,v in ctx.stamp().items()),'STALE_TRANSITION')


def _all_zero(item,fields):
    return all(type(item.get(k)) is int and item[k]==0 for k in fields)


def complete(ctx,engine,ranks,*,stage):
    """Reject incomplete receipts at a fixed, owner-held, drained boundary.

    No timeout, HTTP success or single-rank synchronization proves completion.
    Caller must hold exclusive deployment control until resume. A receipt with
    an unconfirmed owner must never authorize taking over someone else's pause.
    """
    _check(stage in ('drained','applied','no_write','rolled_back'),'UNKNOWN_STAGE')
    _stamp(ctx,engine)
    _check(engine.get('stage')==stage,'STALE_STAGE')
    _check(engine.get('mode')=='wait' and engine.get('pause_acquired') is True and
           engine.get('exclusive_control') is True and engine.get('admission_closed') is True and
           engine.get('paused') is True and engine.get('wait_complete') is True,'PAUSE_UNPROVEN')
    _check(engine.get('has_work') is False and _all_zero(engine,('batch_queue','async_results','active_sequences')),
           'ENGINE_NOT_DRAINED')
    _check(isinstance(ranks,(list,tuple)) and len(ranks)==len(ctx.ranks),'INCOMPLETE_RANKS')
    seen=set()
    for item in ranks:
        _stamp(ctx,item)
        _check(item.get('stage')==stage,'STALE_STAGE')
        rank=item.get('rank')
        _check(type(rank) is int and rank in ctx.ranks and rank not in seen,'INCOMPLETE_RANKS')
        seen.add(rank)
        _check(type(item.get('async_scheduling')) is bool and item.get('synchronized') is True
               and _all_zero(item,('active_readers','pending_streams','pending_outputs')), 'WORKER_NOT_DRAINED')
        if stage=='drained':
            _check(item.get('ready') is True,'WORKER_NOT_READY')
        if stage=='no_write':
            _check(item.get('no_write_proven') is True and item.get('prior_state_intact') is True,
                   'NO_WRITE_UNPROVEN')
        if stage=='applied' and ctx.action=='enable':
            _check(item.get('binding_verified') is True and item.get('armed') is True,'INSTALL_UNPROVEN')
        if stage=='rolled_back' or (stage=='applied' and ctx.action=='disable'):
            _check(item.get('bytes_verified') is True and item.get('restored') is True
                   and item.get('idle_audit') is True
                   and _all_zero(item,('leases','bindings','owners','hooks')), 'RESTORE_UNPROVEN')
    _check(len({r['async_scheduling'] for r in ranks})==1,'ASYNC_MODE_MISMATCH')
    if ctx.invalidate and stage in ('applied','rolled_back'):
        receipt=engine.get('prefix_reset')
        _check(isinstance(receipt,dict) and receipt.get('success') is True and
               receipt.get('reset_external') is False and receipt.get('reset_running_requests') is False
               and _all_zero(receipt,('reusable_old_blocks','live_old_readers')), 'PREFIX_RESET_UNPROVEN')
        _check(all(r.get('local_cache_isolated') is True for r in ranks),'WORKER_CACHE_UNPROVEN')
    return dict(stage=stage, action=ctx.action, ranks=len(seen), async_scheduling=ranks[0]['async_scheduling'],
                resume_allowed=stage!='drained', state_unchanged=stage=='no_write',
                prefix_reset_verified=ctx.invalidate and stage in ('applied','rolled_back'))

def review_replicas(ctx, census, engine_boots, receipts, *, stage):
    """Offline check of two owner-held boundaries. Never opens or resumes a service."""
    from dataclasses import replace
    groups = census['tp']
    _check(set(groups) == set(engine_boots) == {0, 1} and
           all(type(k) is int for k in (*groups, *engine_boots)) and
           all(type(v) is str and v for v in engine_boots.values()) and
           len(set(engine_boots.values())) == 2, 'ENGINE_IDENTITY')
    _check(census['run'] == ctx.service and census['prefix'] is ctx.prefix and
           census['apis'] == [0] and tuple(groups[0]+groups[1]) == ctx.ranks and
           len(groups[0]) == len(groups[1]) in (2, 8) and set(census['boots']) == set(ctx.ranks)
           and len(set(census['boots'].values())) == len(ctx.ranks), 'CONTROL_SCOPE')
    _check(isinstance(receipts, (list, tuple)) and len(receipts) == 2, 'INCOMPLETE_ENGINES')
    checked = {}
    for item in receipts:
        _check(type(item) is dict and item.get('ok') is True, 'ENGINE_REJECTED')
        i = item.get('engine')
        _check(type(i) is int and i in groups and i not in checked and
               item.get('boot') == engine_boots[i], 'ENGINE_IDENTITY')
        workers = item.get('workers')
        _check(isinstance(workers, (list, tuple)) and all(
            type(x) is dict and x.get('ok') is True and type(x.get('engine')) is int
            and x['engine'] == i and x.get('rank') in groups[i]
            and x.get('boot') == census['boots'][x['rank']]
            and x.get('async_scheduling') is census['async_scheduling'] for x in workers),
            'WORKER_IDENTITY')
        _check(_all_zero(item, ('requests',)), 'ENGINE_NOT_DRAINED')
        result = complete(replace(ctx, ranks=tuple(groups[i])), item, workers, stage=stage)
        checked[i] = result['ranks']
    return dict(engines=checked, stage=stage, control_enabled=False, resume_allowed=False,
                business_hits_proven=False, qualification_granted=False)
