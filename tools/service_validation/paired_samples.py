"""Validate the retained schedule and the independent, cumulative worker counters."""
from collections import Counter

from .dedicated_review import require


def count(value):
    return type(value) is int and value >= 0


def schedule_budget(identities,reports,field='counts'):
    """Limit logical scheduler input, once per retained step per member.

    Do not sum over TP replicas, layers or engines. Older archived fixtures may
    lack this field altogether. Missing metadata never supplies a new limit.
    """
    budgets=[x['runtime'].get('max_batched_tokens') for x in identities]
    if all(v is None for v in budgets):
        return None
    require(all(count(v) and v>0 and v==budgets[0] for v in budgets),'SAMPLE_BUDGET_DRIFT')
    limit=budgets[0]
    for r in reports.values():
        for step in r['replica_axis']['steps']:
            sizes=step[field]
            require(all(count(n) and n>0 for n in sizes) and sum(sizes)<=limit,
                    'SAMPLE_STEP_BUDGET')
    return limit


def growth(value, prior=0):
    require(count(value) and count(prior) and value >= prior, 'SAMPLE_COUNTER_REGRESSION')
    return value - prior


def difference(record, previous, keys, observed):
    """Subtract the previous query and this wave's individually checked entries."""
    return {k: growth(growth(record.get(k, 0), previous.get(k, 0)), observed.get(k, 0))
            for k in keys}


class Samples:
    """Only a step limit guarantees a prefix. A smaller batch can still fit after a gap."""

    def __init__(self, report, prior, capacity, budget=512):
        self.report, self.prior = report, prior or {}
        self.capacity = capacity
        axis = report['replica_axis']
        old = self.prior.get('replica_axis', {})
        before = old.get('steps', [])
        steps = axis['steps']
        self.start = len(before)
        self.total = report['steps']
        self.omitted = axis['omitted']
        self.added = growth(self.total, self.prior.get('steps', 0))
        self.hidden = growth(self.omitted, old.get('omitted', 0))
        require(count(capacity) and capacity and len(steps) <= 96 and
                self.total == len(steps) + self.omitted and
                steps[:self.start] == before and
                self.added == len(steps) - self.start + self.hidden, 'SAMPLE_HISTORY')
        for key in ('no_forward', 'dummy', 'sampled'):
            if key in axis or key in old:
                growth(axis[key], old.get(key, 0))
        if prior:
            require(old['engine'] == axis['engine'], 'SAMPLE_ENGINE')
            if not self.added:
                require(report.get('membership_sha256') == prior.get('membership_sha256'),
                        'SAMPLE_MEMBERSHIP')
        self.gaps = set()
        used = 0
        for i, step in enumerate(steps):
            missing = self.hidden if i >= self.start else old['omitted']
            if missing and budget is not None and used + capacity > budget:
                self.gaps.add(i)
            used += len(step['requests'])
        require(budget is None or used <= budget, 'SAMPLE_LIMIT')
        self.minimum = 1
        if self.omitted and len(steps) < 96:
            require(budget is not None and used + capacity > budget, 'SAMPLE_EARLY_OMISSION')
            self.minimum = budget - used + 1
        self.bounds = (self.minimum * self.hidden, capacity * self.hidden)
        self.signature = (self.total, self.omitted, self.added, self.hidden)

    def extra(self, field, observed):
        return growth(growth(self.report[field], self.prior.get(field, 0)), observed)

    def counters(self, attempts, hits):
        current = self.report['attempts']
        old = self.prior.get('attempts', {})
        require(set(current) == {'attempts','consumed','failed','hits','skips'}
                and all(count(v) for v in current.values()) and current['failed'] == 0
                and current['attempts'] == current['consumed'] == current['hits'] + current['skips'],
                'SAMPLE_ATTEMPTS')
        extra = difference(current, old, current,
                           dict(attempts=attempts, consumed=attempts, hits=hits, skips=attempts-hits))
        require(extra['attempts'] == extra['consumed'] == extra['hits'] + extra['skips']
                and not extra['failed'], 'SAMPLE_TALLY')
        return extra['attempts'], extra['hits']

    def partition(self, key, sampled, allowed):
        current = self.report[key]
        old = self.prior.get(key, {})
        require(set(current) <= set(allowed) and set(old) <= set(current) and
                set(sampled) <= set(current), 'SAMPLE_BUCKET')
        return Counter(difference(current, old, current, sampled))

    def evidence(self):
        return dict(completed_steps=self.total, retained_steps=self.total-self.omitted,
                    omitted_total=self.omitted, wave_steps=self.added,
                    schedule_omitted=self.hidden, full_replay=not self.omitted)


def expert_prefix(reports):
    """Verify the common EP sample budget. The caller must also replay the native join."""
    from fault_injection.b3.service_expert_join import SAMPLE_ROWS, SAMPLE_STEPS, sample_count
    require(reports and len({r['completed_steps'] for r in reports})==1,'EP_SAMPLE_SEQUENCE')
    total=reports[0]['completed_steps']
    lengths=[len(r['records']) for r in reports]
    common=min(lengths)
    if total and not common:
        raise ValueError('EP_DETAIL_MISSING 缺少首步明细，核对 DCAT_EP_DETAIL=acceptance 和单步容量')
    for report,n in zip(reports,lengths,strict=True):
        require(count(total) and report['steps']==total and n==sample_count(report)
                and report.get('retained_steps',n)==n and report.get('replayed_steps',common)==common
                and report.get('sample_complete',True) is
                (total==(common if 'replayed_steps' in report else n)), 'EP_SAMPLE_CLOSURE')
        if n<total:
            stream=report['stream']
            streams=stream if isinstance(stream,list) else [stream]
            require(n==SAMPLE_STEPS or all(s['physical_rows']>SAMPLE_ROWS for s in streams)
                    or report.get('detail_limit') in ('EP_LAYER_RAW','EP_LAYER_BUDGET',
                                                       'EP_PAGE_DATA','EP_PAGE_BUDGET'),
                    'EP_SAMPLE_TRUNCATED')
    return dict(completed_steps=total,retained_by_member=lengths,replayed_steps=common,
                omitted_by_member=[total-n for n in lengths],full_replay=total==common)


def expert_delta(current,old=None,*,draining=False):
    """Verify stream growth and late work without inferring missing per-slot history."""
    before=old or {}
    for key in ('epoch','ticket','paths','placement','pins'):
        if before:
            require(current.get(key)==before.get(key),'EP_SAMPLE_IDENTITY')
    prefix=before.get('records',[])
    streams=current['stream']
    if isinstance(streams,dict):
        streams=[streams]
    prior=before.get('stream',[{} for _ in streams])
    if isinstance(prior,dict):
        prior=[prior]
    require(current['records'][:len(prefix)]==prefix and len(streams)==len(prior)>0,'EP_SAMPLE_PREFIX')
    keys=('completed','retained','active_pairs','local_tokens','tokens','from_peer','remote_to_idle',
          'dispatch_steps','hits','selector_reads','last_business')
    deltas=[]
    for live,past in zip(streams,prior,strict=True):
        d=difference(live,past,keys,{})
        require(d['retained']<=d['completed'] and d['dispatch_steps']<=min(d['active_pairs'],d['completed'])
                and d['remote_to_idle']<=d['from_peer']<=d['active_pairs']
                and (d['local_tokens'] or d['remote_to_idle']==d['from_peer']==d['active_pairs'])
                and d['hits']<=d['selector_reads']+d['dispatch_steps'] and
                (live['last_business']>past.get('completed',0) if d['local_tokens'] else not d['last_business'])
                and (not past or d['completed'] or past==live),'EP_SAMPLE_MOVEMENT')
        if past:
            require(all(live[k]==past[k] for k in ('rank','generation','column','placement','max_batched_tokens'))
                    and all(a>=b for k in ('slots','per_engine') for a,b in zip(live[k],past[k],strict=True))
                    and all(live['changed'][k]>=v for k,v in past['changed'].items()),'EP_SAMPLE_OWNER')
        if 'route_changes' in live or 'route_changes' in past:
            require('route_changes' in live and (not past or 'route_changes' in past
                    or past['completed']==0), 'EP_SAMPLE_ROUTE_COUNTER')
            d['route_changes'] = growth(live['route_changes'],past.get('route_changes',0))
            require(d['route_changes']>=d['hits'] and bool(d['route_changes'])==bool(d['hits'])
                    and d['route_changes'] <= (d['tokens'] if d['selector_reads'] else d['active_pairs']),
                    'EP_SAMPLE_ROUTE_COUNTER')
        if draining:
            require(not d.get('route_changes') and not any(d[k] for k in keys[2:]) and live['changed']==past['changed'],'EP_SAMPLE_LATE_WORK')
        deltas.append(d)
    require(len({(d['local_tokens'],d['tokens'],d['completed']) for d in deltas})==1,'EP_SAMPLE_AXIS')
    return deltas
