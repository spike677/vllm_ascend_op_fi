"""Evidence from a single client and two engines. Does not acquire or release a pause."""
from .service_transition_evidence import ReplicaReceipts, _all_zero, _check as require


def _entrances(census, ingress):
    """HTTP completion does not cover detached requests or cancellation work."""
    routes = census.get('routes')
    require(type(routes) is dict and set(routes) == {0, 1}
            and all(type(i) is int for i in routes), 'ROUTE_INVENTORY')
    sealed = set()
    for api in ingress['receipts']:
        at = api.get('sealed_at')
        require(type(at) is int and at >= 0 and at not in sealed, 'ADMISSION_SEQUENCE')
        sealed.add(at)
        inventory = routes[api['api']]
        require(type(inventory) is dict and set(inventory) == {'websocket', 'background'}
                and all(type(value) is bool for value in inventory.values())
                and api.get('routes_checked') is True, 'ROUTE_INVENTORY')
        jobs = api.get('jobs')
        require(type(jobs) is dict and set(jobs) == set(inventory), 'JOB_COVERAGE')
        for kind, enabled in inventory.items():
            job = jobs[kind]
            require(type(job) is dict and job.get('enabled') is enabled
                    and _all_zero(job, ('active', 'awaiting_abort', 'pending_delivery')), 'LIVE_JOB')
            if enabled:
                require(job.get('admission_held') is True and job.get('registration_complete') is True
                        and job.get('engine_finished') is True, 'UNTRACKED_JOB')
    require(max(sealed) < min(r['ack'] for r in ingress['receipts']), 'DRAIN_BEFORE_SEAL')


class NativeReceipts(ReplicaReceipts):
    """Check ordered evidence before accepting the next phase, never emit RPCs.

    Accept a paired reservation before either scheduler enters the vote. Accept
    both release preparations before resume. The coordinator's transport audit
    is independent of the scheduler and worker receipts. No authority is
    inferred from this state machine or a snapshot of is_scheduler_paused.
    """
    def __init__(self, ctx, census, engine_boots, ingress, client):
        super().__init__(ctx, census, engine_boots, ingress)
        require(self.dual, 'DUAL_API_ONLY')
        _entrances(self.census, self.ingress)
        require(type(client) is dict and all(client.get(k) == self.ingress[k] and
                type(client[k]) is type(self.ingress[k]) for k in
                ('operation', 'launch', 'coordinator', 'port', *ctx.stamp())), 'CLIENT_IDENTITY')
        api = client.get('api')
        require(type(api) is int and api in (0, 1) and
                client.get('boot') == self.census['api_roster'][api]['boot'], 'CLIENT_ROSTER')
        group = client.get('dp_engines')
        require(type(group) is tuple and all(type(i) is int for i in group)
                and len(group) == 2 and set(group) == {0,1}, 'DP_ENGINE_GROUP')
        self.group = group
        self._broadcasts = set()

    def accept(self, phase, events, *, broadcast=None):
        require(self.failure is None and self.next_stage is not None, 'TRANSACTION_CLOSED')
        try:
            if phase in ('drained', 'resume'):
                require(phase == self.next_stage, 'UNEXPECTED_STAGE')
                require(type(broadcast) is dict and type(broadcast.get('id')) is str
                        and broadcast['id'] and broadcast['id'] not in self._broadcasts
                        and type(broadcast.get('broadcasts')) is int and broadcast['broadcasts'] == 1
                        and broadcast.get('consensus') is (phase == 'drained'), 'BROADCAST')
                self._broadcasts.add(broadcast['id'])
                self._broadcast_id = broadcast['id']
            else:
                require(broadcast is None, 'UNEXPECTED_BROADCAST')
            super().accept(phase, events)
        except BaseException as error:
            self.uncertain(error)
            raise

    def _pair(self, phase, events):
        super()._pair(phase, events)
        if phase in ('reserve', 'release_ready'):
            for event in events:
                require(_all_zero(event, ('collectives',)) and event.get('pending_operation') is False
                        and event.get('transition_ready') is True, 'DP_NOT_PREPARED')
                if phase == 'reserve':
                    require(event.get('has_work') is False and _all_zero(event, (
                            'requests','running','waiting','streaming','pending_submissions',
                            'active_sequences','batch_queue','async_results','cache_readers')),
                            'PRE_PAUSE_DRAIN')
        elif phase in ('drained', 'resume'):
            self._completion(events, phase == 'drained')

    def _completion(self, events, pausing):
        rounds = set()
        for event in events:
            require(event.get('broadcast_id') == self._broadcast_id
                    and event.get('pause_observed') is pausing
                    and event.get('ticket_checked_in_scheduler') is True, 'CONDITIONAL_TRANSITION')
            sync = event.get('control_sync')
            require(type(sync) is dict and sync.get('completed') is True
                    and sync.get('group') == self.group and all(type(i) is int for i in sync['group'])
                    and sync.get('operation') == event['operation']
                    and sync.get('broadcast_id') == self._broadcast_id
                    and sync.get('boot') == event['boot'] and sync.get('ticket') == event['ticket']
                    and sync.get('scope') == 'dp_cpu' and sync.get('status') == 'ok'
                    and type(sync.get('round')) is int and sync['round'] >= 0, 'DP_COMPLETION')
            rounds.add(sync['round'])
            if pausing:
                require(sync.get('op') == 'SUM' and type(sync.get('votes')) is int
                        and sync['votes'] == len(self.group) and _all_zero(sync, ('unfinished',)),
                        'PAUSE_VOTE')
            else:
                require(sync.get('op') == 'MAX' and _all_zero(sync, ('unfinished',))
                        and sync.get('release_confirmed') is True, 'RESUME_MAX')
        require(len(rounds) == 1, 'DP_ROUND')
