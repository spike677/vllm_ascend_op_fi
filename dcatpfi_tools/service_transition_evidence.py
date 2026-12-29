"""Evidence gates for an existing SchedulerControl. These functions do not call a service."""
from dataclasses import dataclass

from fault_injection.b3.service_profiles import replica_shape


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


def _natural(value):
    return type(value) is int and value >= 0


def _same_operation(ctx, item, ingress):
    _stamp(ctx, item)
    _check(all(type(item.get(k)) is type(ingress[k]) and item[k] == ingress[k]
               for k in ('port', 'operation', 'coordinator', 'launch')),
           'FOREIGN_COORDINATOR')


def review_ingress(ctx, census, ingress):
    """Check the closed-entrance barrier, without acquiring a pause or opening a gate."""
    from .service_replicas import capture_id
    apis = census.get('apis')
    roster = census.get('api_roster')
    if census.get('width') == 1:
        _check(replica_shape(census.get('profile'), census['width']) and
               census.get('development_only') is True and roster is not None and
               census.get('phase') == 'startup' and census.get('lb') == 'internal' and
               census.get('operation') == capture_id(census, 'startup'), 'DEVELOPMENT_SCOPE')
    _check(apis in ([0], [0, 1]) and all(_natural(i) for i in apis) and
           type(census.get('api_count', len(apis))) is int and
           census.get('api_count', len(apis)) == len(apis), 'API_COUNT')
    if roster is not None:
        _check(type(roster) is dict and all(_natural(i) for i in roster) and
               set(roster) == set(apis), 'API_ROSTER')
    if apis == [0]:
        # Historical single-entrance evidence retains its original scope.
        _check(ingress is None, 'UNEXPECTED_MULTI_API')
        return
    _check(type(ingress) is dict and roster is not None, 'MULTI_API_COORDINATOR_REQUIRED')
    _stamp(ctx, ingress)
    _check(census['run'] == ctx.service and census.get('phase') == 'startup' and
           census.get('api_count') == 2 and census.get('lb') == 'internal' and
           replica_shape(census.get('profile'), census.get('width')) and
           len(ctx.ranks) == 2 * census['width'] and _natural(census.get('port')) and
           0 < census['port'] <= 65535 and census['port'] == ingress.get('port') and
           census.get('operation') == ingress.get('launch') == capture_id(census, 'startup'),
           'FOREIGN_DISCOVERY')
    _check(all(type(ingress.get(k)) is str and ingress[k] for k in ('operation', 'coordinator'))
           and ingress['operation'] != ingress['launch'] and ingress.get('exclusive') is True
           and ingress.get('closed') is True and ingress.get('roster_locked') is True and
           _natural(ingress.get('sequence')), 'COORDINATOR_REQUIRED')
    rows = ingress.get('receipts')
    _check(type(rows) is list and len(rows) == len(apis), 'API_COUNT')
    seen, boots, pids, tickets, acks = set(), set(), set(), set(), set()
    for row in rows:
        _same_operation(ctx, row, ingress)
        i, boot, pid = row.get('api'), row.get('boot'), row.get('pid')
        _check(_natural(i) and i in roster and i not in seen and
               type(boot) is str and len(boot) == 32 and boot not in boots and
               _natural(pid) and pid > 0 and pid not in pids and
               roster[i] == dict(pid=pid, boot=boot), 'API_PROCESS')
        ticket, ack = row.get('ticket'), row.get('ack')
        _check(type(ticket) is str and ticket and ticket not in tickets and
               _natural(ack) and ack not in acks and ack < ingress['sequence'] and
               row.get('stage') == 'closed' and row.get('held') is True and
               row.get('ready') is True and row.get('ok') is True and
               _all_zero(row, ('accepted', 'streams', 'submissions', 'pending_outputs',
                               'cancellations', 'pending_admissions')), 'INGRESS_DRAIN')
        seen.add(i)
        boots.add(boot)
        pids.add(pid)
        tickets.add(ticket)
        acks.add(ack)


def review_dispatch(ctx, item, ingress):
    """Each engine sees one invocation per stage from the same coordinator."""
    _same_operation(ctx, item, ingress)
    _check(type(item.get('dispatches')) is int and item['dispatches'] == 1 and
           item.get('roster_locked') is True and item.get('admission_closed') is True,
           'ENGINE_DISPATCH')


def review_reopen(ctx, census, ingress, final, verified_at):
    """Offline audit of a decision issued after both engine confirmations."""
    review_ingress(ctx, census, ingress)
    _same_operation(ctx, final, ingress)
    _check(_natural(verified_at) and _natural(final.get('sequence')) and
           ingress['sequence'] < verified_at < final['sequence'] and
           final.get('verified_both') is True and final.get('roster_locked') is True and
           type(final.get('decision')) is str and final['decision'], 'EARLY_REOPEN')
    rows = final.get('receipts')
    _check(type(rows) is list and len(rows) == 2, 'REOPEN_COUNT')
    held = {x['api']: x for x in ingress['receipts']}
    acks = set()
    for item in rows:
        _same_operation(ctx, item, ingress)
        i, ack = item.get('api'), item.get('ack')
        _check(_natural(i) and i in held and _natural(ack) and ack > final['sequence']
               and ack not in acks and item.get('ok') is True and item.get('stage') == 'reopened'
               and item.get('continuous_hold') is True and item.get('decision') == final['decision']
               and all(type(item.get(k)) is type(held[i][k]) and item[k] == held[i][k]
                       for k in ('pid', 'boot', 'ticket')), 'REOPEN_RECEIPT')
        del held[i]
        acks.add(ack)


def _replica_identity(ctx, census, engine_boots):
    groups = census.get('tp')
    workers = census.get('boots')
    _check(type(groups) is dict and type(engine_boots) is dict
           and set(groups) == set(engine_boots) == {0, 1}
           and all(_natural(k) for k in (*groups, *engine_boots))
           and all(type(v) is str and v for v in engine_boots.values())
           and len(set(engine_boots.values())) == 2, 'ENGINE_IDENTITY')
    _check(census.get('run') == ctx.service and census.get('prefix') is ctx.prefix
           and type(census.get('async_scheduling')) is bool
           and all(type(g) in (list, tuple) and all(_natural(i) for i in g) for g in groups.values())
           and (*groups[0], *groups[1]) == ctx.ranks
           and type(census.get('width', len(groups[0]))) is int
           and len(groups[0]) == len(groups[1]) == census.get('width', len(groups[0]))
           and (len(groups[0]) in (2, 8) or len(groups[0]) == 1
                and census.get('development_only') is True and census.get('width') == 1)
           and type(workers) is dict and set(workers) == set(ctx.ranks)
           and all(_natural(i) and type(boot) is str and boot for i, boot in workers.items())
           and len(set(workers.values())) == len(ctx.ranks), 'CONTROL_SCOPE')
    return groups


def review_replicas(ctx, census, engine_boots, receipts, *, stage, ingress=None):
    """Offline check of two owner-held boundaries. Never opens or resumes a service."""
    from dataclasses import replace
    review_ingress(ctx, census, ingress)
    groups = _replica_identity(ctx, census, engine_boots)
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
            and x['engine'] == i and _natural(x.get('rank')) and x['rank'] in groups[i]
            and x.get('boot') == census['boots'][x['rank']]
            and x.get('async_scheduling') is census['async_scheduling'] for x in workers),
            'WORKER_IDENTITY')
        if ingress is not None:
            review_dispatch(ctx, item, ingress)
            _check(all(w.get('operation') == ingress['operation'] for w in workers),
                   'STALE_WORKER_OPERATION')
        _check(_all_zero(item, ('requests',)), 'ENGINE_NOT_DRAINED')
        result = complete(replace(ctx, ranks=tuple(groups[i])), item, workers, stage=stage)
        checked[i] = result['ranks']
    return dict(engines=checked, stage=stage, control_enabled=False, resume_allowed=False,
                business_hits_proven=False, qualification_granted=False)


class ReplicaReceipts:
    """Validate both engines at each boundary, without operating the service.

    Passing one phase does not grant a pause, a write, or permission to resume.
    A timeout, duplicate, invalid receipt or out-of-order event closes the
    transaction permanently. A late reply cannot repair an uncertain switch.
    """
    def __init__(self, ctx, census, engine_boots, ingress):
        from copy import deepcopy
        self.ctx = ctx
        self.census, self.boots, self.ingress = deepcopy((census, engine_boots, ingress))
        self.dual = census.get('apis') == [0, 1]
        ep = census.get('ep')
        _check(type(ep) in (list,tuple) and len(ep)==len(ctx.ranks)
               and all(type(r) is int for r in ep) and set(ep)==set(ctx.ranks), 'EP_MEMBERS')
        review_ingress(ctx, census, ingress if self.dual else None)
        _replica_identity(ctx, census, engine_boots)
        _check(type(ingress) is dict, 'INGRESS_DRAIN')
        if not self.dual:
            _check(type(ingress.get('api')) is int and ingress['api']==0 and ingress.get('closed') is True
                   and _all_zero(ingress, ('accepted','streams','submissions','pending_outputs'))
                   and all(type(ingress.get(k)) is type(v) and ingress[k]==v for k,v in ctx.stamp().items()),
                   'INGRESS_DRAIN')
        self.operation = self.ingress.get('operation')
        self.previous = self.ingress.get('sequence')
        _check(type(self.operation) is str and self.operation and _natural(self.previous), 'OPERATION')
        self.tickets = {}
        self.next_stage = 'reserve'
        self.outcome = None
        self.failure = None

    def uncertain(self, why):
        if self.failure is None:
            self.failure = (self.next_stage, str(why))
        self.next_stage = None

    def accept(self, phase, events):
        _check(self.failure is None and self.next_stage is not None, 'TRANSACTION_CLOSED')
        try:
            if self.next_stage == 'outcome':
                _check(phase=='applied' or self.ctx.action=='enable' and
                       phase in ('rolled_back','no_write'), 'OUTCOME')
                self.outcome = phase
            else:
                _check(phase==self.next_stage, 'UNEXPECTED_STAGE')
            if phase=='reopen':
                self._reopened(events)
                self.next_stage = None
                return
            self._pair(phase, events)
            self.next_stage = {'reserve':'drained','drained':'outcome','outcome':'release_ready',
                               'release_ready':'resume','resume':'verified','verified':'reopen'}[self.next_stage]
        except BaseException as error:
            self.uncertain(error)
            raise

    def _pair(self, phase, events):
        _check(type(events) is list and len(events)==2 and
               all(type(r) is dict and _natural(r.get('engine')) for r in events)
               and {r['engine'] for r in events}=={0,1}, 'INCOMPLETE_'+phase)
        sends, replies = [], []
        for event in events:
            if self.dual:
                review_dispatch(self.ctx,event,self.ingress)
            i = event['engine']
            _check(event.get('ok') is True and event.get('operation')==self.operation
                   and event.get('stage')==phase and event.get('boot')==self.boots[i]
                   and event.get('tp')==self.census['tp'][i] and event.get('ep')==self.census['ep']
                   and all(_natural(v) for v in (*event['tp'], *event['ep']))
                   and all(type(event.get(k)) is type(v) and event[k]==v for k,v in self.ctx.stamp().items()),
                   'STALE_'+phase)
            send, done = event.get('send'), event.get('reply')
            _check(type(send) is type(done) is int and self.previous < send < done, 'COORDINATOR_ORDER')
            sends.append(send)
            replies.append(done)
            self._check_ticket(phase, event)
        _check(len(set(sends+replies))==4,'DUPLICATE_EVENT')
        if phase in ('drained','resume'):
            _check(max(sends)<min(replies),'SEQUENTIAL_'+phase)
        if phase in ('drained',self.outcome):
            proof = review_replicas(self.ctx,self.census,self.boots,events,stage=phase,
                                    ingress=self.ingress if self.dual else None)
            _check(sum(proof['engines'].values())==len(self.ctx.ranks),'WORKER_COVERAGE')
        self.previous = max(replies)

    def _check_ticket(self, phase, event):
        i, ticket = event['engine'], event.get('ticket')
        if phase=='reserve':
            _check(type(ticket) is str and ticket and ticket not in self.tickets.values()
                   and event.get('scheduler_owned') is True and event.get('paused') is False
                   and event.get('exclusive_control') is True and _all_zero(event,('collectives',))
                   and event.get('pending_operation') is False,'RESERVATION')
            self.tickets[i]=ticket
        _check(type(ticket) is str and ticket==self.tickets[i] and event.get('epoch_intact') is True
               and event.get('exclusive_control') is True and event.get('admission_closed') is True,
               'FOREIGN_OR_LOST_PAUSE')
        if phase in ('drained',self.outcome):
            _check(all(w.get('operation')==self.operation for w in event.get('workers',())),
                   'STALE_WORKER_OPERATION')
        if phase in ('drained',self.outcome,'release_ready'):
            _check(event.get('paused') is True and event.get('scheduler_owned') is True
                   and event.get('has_work') is False and _all_zero(event, (
                       'requests','running','waiting','streaming','batch_queue','async_results',
                       'active_sequences','pending_submissions','cache_readers')), 'DRAIN_INCOMPLETE')
        if phase=='release_ready':
            _check(event.get('cache_checked') is True and event.get('ready_to_release') is True
                   and event.get('same_binding_state') is True, 'NOT_READY_TO_RELEASE')
        if phase=='resume':
            _check(event.get('paused') is False and event.get('peer_completed') is True
                   and type(event.get('attempts')) is int and event['attempts']==1,'PARTIAL_RESUME')
        if phase=='verified':
            _check(event.get('healthy') is True and event.get('paused') is False
                   and event.get('owner_released') is True and event.get('binding_expected') is True
                   and event.get('audit_matches') is True, 'POST_STATE')

    def _reopened(self, final):
        if self.dual:
            review_reopen(self.ctx,self.census,self.ingress,final,self.previous)
            return
        _check(final.get('operation')==self.operation
               and all(type(final.get(k)) is type(v) and final[k]==v for k,v in self.ctx.stamp().items())
               and type(final.get('sequence')) is int and final['sequence']>self.previous
               and type(final.get('api')) is int and final['api']==0
               and final.get('verified_both') is True, 'EARLY_REOPEN')


@dataclass(frozen=True)
class ExternalCacheScope:
    """Read-only observation of one bound cache domain. Never a transition permit."""

    service: str
    generation: int
    owner: str
    action: str
    domain: str
    # Each ordered entry identifies engine, global worker rank, boot and connector.
    members: tuple
    impact: str

    def __post_init__(self):
        if (type(self.generation) is not int or self.generation <= 0
                or not all(type(v) is str and v for v in (self.service, self.owner, self.domain))
                or self.action not in ('enable', 'disable', 'rollback')
                or self.impact not in ('kv_invariant', 'may_change_kv')
                or type(self.members) is not tuple or not self.members):
            raise ValueError('KV_SCOPE')
        seen = set()
        for m in self.members:
            if (type(m) is not tuple or len(m) != 4
                    or not all(type(v) is int and v >= 0 for v in m[:2])
                    or not all(type(v) is str and v for v in m[2:])
                    or m[1] in seen):
                raise ValueError('KV_MEMBERS')
            seen.add(m[1])

    def review(self, phase, receipts):
        """Validate the same observed operation before writing and on close.

        A count of completed transfers is insufficient. Partial publication
        and pending invalidations still block affected scopes.
        """
        if phase not in ('prepare', 'close'):
            return 'UNKNOWN_PHASE'
        if type(receipts) not in (tuple, list) or len(receipts) != len(self.members):
            return 'MEMBER_MISMATCH'
        for expected, r in zip(self.members, receipts):
            if type(r) is not dict or type(r.get('member')) not in (tuple, list):
                return 'MISSING_RECEIPT'
            member = tuple(r['member'])
            if member != expected or any(type(x) is not type(y) for x, y in zip(member, expected)):
                return 'MEMBER_MISMATCH'
            if (r.get('phase') != phase or r.get('service') != self.service
                    or r.get('owner') != self.owner or r.get('action') != self.action
                    or type(r.get('generation')) is not int or r['generation'] != self.generation):
                return 'STALE_RECEIPT'
            if r.get('domain') != self.domain:
                return 'DOMAIN_MISMATCH'
            counters = [r.get(key) for key in ('pending', 'invalid', 'writes_attempted')]
            if any(type(v) is not int or v < 0 for v in counters):
                return 'UNKNOWN_COUNTERS'
            if r['pending'] or r['invalid']:
                return 'INCOMPLETE_IO'
            if r.get('evidence') == 'writer_paths_sealed':
                if r['writes_attempted']:
                    return 'UNEXPECTED_PUBLISH'
                if r.get('private_copy') is not True:
                    return 'READ_ALIAS_UNKNOWN'
            elif self.impact != 'kv_invariant' or r.get('evidence') != 'invariant_proven':
                return 'UNPROVEN_EFFECT'
            if phase == 'close' and r.get('local_restored') is not True:
                return 'LOCAL_RESTORE_UNKNOWN'
        return 'KV_CONDITION_ONLY'
