"""Audit one visible QSA + expert binding on the four-Worker Qwen4 profile.

The startup declaration, grant and both physical branches must agree. No
independent projection or expert task can stand in for this generation.
"""
from dataclasses import dataclass
from inspect import signature
from types import SimpleNamespace

from dcatpfi_tools import service_combined as product
from fault_injection.b3.service_combined_scope import preflight, temporary_contract
from fault_injection.b3.service_expert_layers import check_prefix, decode_layers, encode_layers
from . import paired_images, paired_q4, saturation_review
from .dedicated_review import require, switch
from .paired_samples import expert_prefix,expert_delta
from .replica_projection_review import check_routing, engine_rows


@dataclass(frozen=True)
class Pair(paired_images.Binding):
    readers: dict
    plan: object

    def verify_prepared(self, rows, owners):
        require((self.plan is not None) == callable(getattr(product, 'service_plan', None)),
                'PAIRED_COMBINED_PLAN_API')
        options = {} if self.plan is None else {'plan': self.plan}
        if 'profile' in signature(product.verify_prepared).parameters:
            options['profile']=self.view['identity'][0]['profile']
        product.verify_prepared(rows, self.sites, owners, name=self.row['internal'], **options)


def projection_axis(records, declared, mode, *, model=None):
    """Check every startup witness against the declared layer axis, before any calls.

    Product preflight checks split widths against each TP group, physical
    paths, ownership and tickets. A visible merge still has two logical
    readers but exactly one physical QMM. A borrowed input cannot use it.
    """
    first = records[0]
    skipped, merged = (first.get(k, []) for k in ('excluded_pairs', 'fused_pairs'))
    require(not merged or mode in ('saturation', 'requant'), 'PAIRED_FUSED_MODE')
    if merged and model is not None:
        from fault_injection.b3 import service_combined_scope as scope
        # dev200 predates the explicit joint-reader contract. Its receipts
        # remain subject to that installed version's own preflight.
        if hasattr(scope, 'joint_mode'):
            groups = [g for g in model['binding_groups'] if g['roles'] == ['qkv', 'qsa_index']]
            require(len(groups) == 1 and groups[0].get('joint') == dict(
                modes=['saturation', 'requant'], reader='joint_qkv_indexer.1',
                operator='triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out'),
                'PAIRED_JOINT_CONTRACT')
    for site in records:
        for key, pairs in (('excluded_pairs', skipped), ('fused_pairs', merged)):
            local = site.get(key, [])
            require(type(local) is list and (key not in site or local) and local == pairs
                    and all(type(p) is dict and type(p.get('layer')) is int for p in local)
                    and [p['layer'] for p in local] == sorted({p['layer'] for p in local}),
                    'PAIRED_FUSED_OWNERS')
    omitted = {p['layer'] for p in skipped}
    joint = {p['layer']: p['path'] for p in merged}
    require(not omitted.intersection(joint) and omitted.union(joint) <= set(declared),
            'PAIRED_FUSED_AXIS')
    if mode=='previous_scale':
        unshared=records[0].get('unshared',[])
        require(type(unshared) is list and all(type(i) is int for i in unshared)
                and unshared==sorted(set(unshared)) and set(unshared)<=set(declared)-omitted
                and all(s.get('unshared',[])==unshared and 'expert' not in s and
                        s['qsa']['dispatch']['scale_edge']['unshared']==unshared for s in records),
                'PAIRED_SCALE_SCOPE')
        omitted.update(unshared)
        require(omitted!=set(declared),'PAIRED_SCALE_SCOPE')
    visible = sorted(set(declared) - omitted)
    for site in records:
        require(('qsa' in site) == bool(visible), 'PAIRED_FUSED_BRANCH')
        if not visible:
            continue
        dispatch = site['qsa']['dispatch']
        readers = dispatch['readers']
        require(all(dispatch.get(k) == site.get(k) and (k in dispatch) == (k in site)
                    for k in ('excluded_pairs', 'fused_pairs'))
                and all(type(r['layer']) is int for r in readers)
                and sorted(r['layer'] for r in readers) == visible, 'PAIRED_FUSED_DISPATCH')
        for reader in readers:
            layer = reader['layer']
            if layer in joint:
                require(reader.get('fused') is True and reader['hot'] is True
                        and reader['share_eligible'] is False
                        and reader['index'] == reader['qkv'] == joint[layer], 'PAIRED_FUSED_READER')
            else:
                require('fused' not in reader and reader['index'] != reader['qkv'], 'PAIRED_SPLIT_READER')
    return visible


def _plan(name, owners, records, spec, profile):
    """Pin the expected branch set at discovery, before reading open or query."""
    compile_plan = getattr(product, 'service_plan', None)
    accepts_plan = 'plan' in signature(product.verify_prepared).parameters
    if compile_plan is None:
        # The original dev186 ABI has neither a compiler nor a plan argument.
        require(not accepts_plan and 'plan' not in signature(product.joined_status).parameters,
                'PAIRED_COMBINED_PLAN_API')
        return None
    require(accepts_plan, 'PAIRED_COMBINED_PLAN_API')
    options={'profile':profile} if 'profile' in signature(compile_plan).parameters else {}
    expected = compile_plan(name, owners, records, **options)
    # Determine the expected physical branches before reading any Worker
    # execution records. Legacy two-branch receipts declare no exclusions.
    required=('qsa','expert')
    if options:
        from fault_injection.b3 import service_combined_scope as scope
        model=scope.installed()[1]['models'][profile]
        declared=next(f['layers'] for f in model['families'] if f['role']=='qkv')
        if not projection_axis(records, declared, spec['mode'], model=model):
            required=('expert',)
        elif spec['mode']=='previous_scale':
            required=('qsa',)
    require(expected.name == name and expected.service == owners.service
            and expected.version == spec['version'] and expected.policy == spec['recovery']
            and expected.roles == required
            and expected.members == tuple(zip(owners.members, owners.boots, strict=True)),
            'PAIRED_COMBINED_PLAN')
    return expected


def discovery(view, owners, row):
    """Check the model and actual readers before accepting a separate grant."""
    name = row['internal']
    require(len(owners.members) == 4 and tuple(map(len, owners.tp)) == (2, 2)
            and row['task'] == 'q4-combined' and name in product.names()
            and row['target_filter'] == {} and row['recovery'] == 'ONLINE_CHECK_REQUIRED',
            'PAIRED_COMBINED_SCOPE')
    records = [entry['sites'].get(name) for entry in view['sites']]
    require(all(s and s.get('reason') == 'ValueError SERVICE_READ_ONLY'
                and 'permit' not in s and s.get('site') == product.site(name)
                and s.get('witness') == s.get('binding') for s in records),
            'PAIRED_COMBINED_DISCOVERY')
    proof = preflight(records, owners, view['identity'], name)
    spec = temporary_contract(name)
    require(row['operation']['mode'] == spec['mode']
            and row['operation']['semantic_version'] == proof['version'], 'PAIRED_COMBINED_TARGET')
    return records, proof, _plan(name, owners, records, spec, view['identity'][0]['profile'])


def bind(view, owners, row, grant):
    """Called only after the collector checked the original grant bytes and census."""
    records, proof, plan = discovery(view, owners, row)
    require(grant['targets'][row['internal']] == {str(s['rank']): s['binding'] for s in records},
            'PAIRED_COMBINED_TARGET')
    sites = {str(s['rank']): dict({k: v for k, v in s.items() if k != 'reason'}, permit=grant['sha256'])
             for s in records}
    readers = dict(qsa=proof['scope']['qsa'], missing=proof['missing'])
    if 'expert' in _roles(plan):
        readers['expert']=records[0]['expert']['dispatch']['readers']
    else:
        readers['scale_edge']=proof['scope']['scale_edge']
    return Pair(row, view, sites, proof['binding'], grant, None, readers, plan)


def _roles(plan):
    return set(plan.roles) if plan is not None else {'qsa','expert'}


def active_report(report, active, rank, *, closing=False, plan=None):
    # The raw EP packet is pending until reconciled across the actual TP columns.
    require(report['key'] == active['key'] and report['rank'] == rank
            and set(report['branches']) == _roles(plan) and report['idle'] is False
            and report['pins'] > 0 and (report['expert_totals']['pending_join'] is False
                if 'expert' in _roles(plan) else 'expert_totals' not in report) and all(
                b['idle'] is False and b['pins'] > 0 and b['open_step'] is False
                and b['recovery_required'] is False
                for b in report['branches'].values()), 'PAIRED_COMBINED_UNRESOLVED')
    # A failed observation without an outstanding call must not suppress the
    # ordinary compare-and-clean attempt. The original error remains terminal.
    if not closing:
        require(not report['attempts']['failed'] and not any(
                b['first_failure'] or b['rejected'] or b['attempts']['failed']
                for b in report['branches'].values()), 'PAIRED_COMBINED_FAILED')


def joint_reads(site, branches):
    """The planned physical paths must close once per step, including zero on idle Workers."""
    paths = {p['path'] for p in site.get('fused_pairs', [])}
    qsa = branches.get('qsa', {})
    if not paths:
        require('joint_reads' not in qsa, 'PAIRED_UNPLANNED_JOINT')
        return
    steps = qsa.get('steps')
    reads = qsa.get('joint_reads')
    require(type(steps) is int and steps >= 0 and type(reads) is dict and set(reads) == paths
            and all(type(n) is int and n == steps for n in reads.values()), 'PAIRED_JOINT_READS')
    for path in paths:
        routes = qsa['reader_routes'].get(path, {})
        require(qsa['physical_reads'].get(path, 0) == steps
                and all(k.startswith('local/') for k in routes)
                and sum(r['calls'] for r in routes.values()) == steps, 'PAIRED_JOINT_PHYSICAL')


def replay_status(controller, rows, summary):
    """Replay raw per-column calls, DP crop, TP reduction and both sets of reads."""
    require(len(rows) == len(controller.members)
            and all(set(r.get('branches', ())) == _roles(controller._active_plan) for r in rows),
            'PAIRED_COMBINED_REPORTS')
    if 'expert' in _roles(controller._active_plan):
        expert_prefix([r['branches']['expert'] for r in rows])
    else:
        require(all('expert_totals' not in r for r in rows),'PAIRED_SCALE_SCOPE')
    copies = [dict(r) for r in rows]
    actual = product.reconcile(controller, copies)
    require(actual == summary and copies == rows, 'PAIRED_COMBINED_COUNTERS')
    for rank, row in zip(controller.members, rows, strict=True):
        joint_reads(controller.active_discovery[str(rank)], row['branches'])
    return actual


def _axis(row, old, identity, paths, *, shared=False, common=None):
    ep=row['branches']['expert']
    tracks=decode_layers(ep,identity['rank'],ep['paths'])
    if common is not None:
        tracks=[visits[:common] for visits in tracks]
    if 'stream' in ep:
        expert_delta(ep,old['branches']['expert'] if old else None)
    if old:
        prefix=old['branches']['expert']['records']
        require(ep['records'][:len(prefix)]==prefix,'PAIRED_COMBINED_HISTORY')
    if paths:
        qsa=row['branches']['qsa']
        axis=qsa['replica_axis']
        require(all('requests' in t for t in axis['steps']),
                'PAIRED_COMBINED_AXIS_DETAIL_MISSING')
        observed=saturation_review.qsa_reads(qsa,old['branches']['qsa'] if old else None,identity,paths,shared=shared)
        if 'joint_reads' in qsa:
            observed[2]['joint_reads'] = dict(qsa['joint_reads'])
    else:
        require('qsa' not in row['branches'] and tracks,'PAIRED_EXPERT_SCOPE')
        steps=[{k:v['frame'][k] for k in ('slots','requests','counts')} for v in tracks[0]
               if not v['frame']['dummy']]
        keys=set()
        for s in steps:
            n=len(s['requests'])
            require(0<n==len(set(s['requests']))==len(s['slots'])==len(set(s['slots']))==len(s['counts'])
                    and all(type(i) is int and 0<=i<identity['capacity'] for i in s['slots'])
                    and all(type(i) is int and i>0 for i in s['counts']),'PAIRED_EXPERT_AXES')
            keys.update(s['requests'])
        observed=(keys,set(),None)
        axis=dict(steps=steps,engine=identity['replica']['engine'])
    for visits in tracks:
        frames = [v['frame'] for v in visits if not v['frame']['dummy']]
        q=axis['steps']
        count=min(len(frames),len(q))
        require(len(frames)<=len(q)+axis.get('omitted',0) and len(q)<=len(frames)+ep['steps']-len(visits)
                and all(not frame['profile'] for frame in frames)
                and all(all(frame[k]==step[k] for k in ('counts','slots','requests'))
                        for frame,step in zip(frames[:count],q[:count],strict=True)),
                'PAIRED_COMBINED_LOCAL_AXIS')
    joints={}
    if shared:
        from .ep_layer_review import joint_slots
        # Only count the suffix of the verified history. A shared input
        # can have two consumers. These are changed reads, not unique tokens.
        previous_steps=len(old['branches']['expert']['records']) if old else 0
        joints['expert']=sum(joint_slots(visit['reads'][0]['domains'])
                             for layer in tracks for visit in layer[previous_steps:])
        if paths:
            start=len(old['branches']['qsa']['replica_axis']['steps']) if old else 0
            joints['qsa']=sum(fields[2] for s in axis['steps'][start:]
                              for fields in s.get('shared_fields',{}).values())
        # Only scheduling provenance is replicated. Per-operand numerical
        # measurements have already been checked against each report above.
        axis=dict(axis,steps=[{k:v for k,v in step.items() if k!='shared_fields'}
                              for step in axis['steps']])
    return (*observed,joints,axis)


def shared_wave(seen, rows, previous, roles):
    def count(row,role):
        if not row:
            return (0,0,0)
        branch=row['branches'][role] if role=='qsa' else row['expert_totals']
        attempts=branch['attempts']
        readers=branch['readers'] if role=='qsa' else 2*branch['dispatch_steps']
        return attempts['hits'],attempts['consumed'],readers
    out={}
    for role in sorted(roles):
        delta=[]
        for i,row in enumerate(rows):
            before=count(previous[i] if previous else None,role)
            after=count(row,role)
            delta.append(tuple(t-s for s,t in zip(before,after,strict=True)))
        hits,calls,reads=map(list,zip(*delta,strict=True))
        joint=[s[-2][role] for s in seen]
        require(all(0<=h<=c<=r and (not n or h>0)
                    for (h,c,r),n in zip(delta,joint,strict=True)), 'PAIRED_COMBINED_SHARED')
        out[role]=dict(hits=hits,calls=calls,readers=reads,
                       joint_by_owner=joint,joint_slots=sum(joint))
    return out


def _scale_wave(controller, rows, previous, readers, count, live):
    """Count input positions per engine. Per-shard changes need not be equal."""
    from .qsa_producer_review import validate_operand
    owners=controller.owners
    paths={r[k] for r in readers for k in ('qkv','index')}
    axes,keys,receipts,missing=[],[],[],[]
    for i,(row,identity) in enumerate(zip(rows,controller.identity,strict=True)):
        q=row['branches']['qsa']
        old=previous[i]['branches']['qsa'] if previous is not None else None
        received,_,proof=saturation_review.qsa_reads(q,old,identity,paths)
        totals=validate_operand(q,'previous_scale',readers)
        producers=q['scale_history']['producers']
        if old is not None:
            for path,before in old['scale_history']['producers'].items():
                require(all(producers[path].get(k,0)>=v for k,v in before.items() if k!='index'),
                        'PAIRED_SCALE_REGRESSION')
        # A healthy index prefix and a numerically equal donor are not misses.
        missing.append(sorted(k for k,v in producers.items() if not v.get('target_rows')))
        receipts.append(dict(proof,rank=row['rank'],outcomes=totals,producers=producers))
        keys.append(received)
        axes.append(q['replica_axis'])
    groups=engine_rows(owners,keys,axes)
    complete=not any(x['omitted'] for x in axes)
    if complete:
        check_routing(groups,count)
    else:
        require(sum(map(len,groups))<=count,'PAIRED_COMBINED_TRAFFIC')
    return dict(name=controller.current['key'][3],tokens=live['effective_tokens'],requests=count,
                schedule_complete=complete,full_replay=complete,qsa_omitted=[a['omitted'] for a in axes],
                requests_by_engine=[len(g) for g in groups],qsa=receipts,missing_qsa_by_rank=missing,
                members=live['members'])


def wave(controller, rows, summary, previous, count):
    live = replay_status(controller, rows, summary)
    ids, owners = controller.identity, controller.owners
    name = controller.current['key'][3]
    first = controller.active_discovery[str(owners.members[0])]
    if 'expert' not in _roles(controller._active_plan):
        require(temporary_contract(name)['mode']=='previous_scale','PAIRED_SCALE_SCOPE')
        return _scale_wave(controller,rows,previous,first['qsa']['dispatch']['readers'],count,live)
    paths=({p[k] for p in first['qsa']['dispatch']['readers'] for k in ('qkv','index')}
           if 'qsa' in _roles(controller._active_plan) else set())
    shared=temporary_contract(name)['mode']=='shared_int8'
    routes=[r['branches']['expert'] for r in rows]
    coverage=expert_prefix(routes)
    seen = [_axis(r, previous[i] if previous else None, ids[i], paths, shared=shared,
                  common=coverage['replayed_steps'])
            for i, r in enumerate(rows)]
    axes = [s[-1] for s in seen]
    groups = engine_rows(owners, [s[0] for s in seen], axes)
    qsa_missing=[a.get('omitted',0) for a in axes]
    schedule_complete=not any(qsa_missing) if paths else coverage['full_replay']
    if schedule_complete:
        check_routing(groups,count)
    else:
        require(sum(map(len,groups))<=count and all(
            len({qsa_missing[owners.members.index(r)] for r in team})==1 for team in owners.tp),
            'PAIRED_COMBINED_TRAFFIC')
    coverage.update(schedule_complete=schedule_complete,qsa_omitted=qsa_missing,
                    full_replay=coverage['full_replay'] and schedule_complete)
    covered = {p for r in routes for p, s in zip(r['paths'], r['stream'], strict=True)
               if s['changed']['w13'] > 0}
    extra=coverage
    if shared:
        extra['shared']=shared_wave(seen,rows,previous,_roles(controller._active_plan))
    if temporary_contract(name)['mode']=='transfer':
        from .qsa_producer_review import validate_operand
        for row in rows:
            local=row['branches'].get('qsa')
            if local and local['steps']:
                validate_operand(local,'transfer')
        extra['changed_by_path']=[{p:dict(s['changed']) for p,s in zip(
            r['paths'],r['stream'],strict=True)} for r in routes]
    return dict(name=name, tokens=live['effective_tokens'], requests=count, **extra,
                requests_by_engine=[len(g) for g in groups],
                qsa=[s[2] for s in seen], missing_qsa_by_rank=[sorted(paths-s[1]) for s in seen],
                missing_w13=sorted(set(routes[0]['paths'])-covered), members=live['members'])


def _expert(row):
    return dict(row['branches']['expert'], **row['expert_totals'])


def restored(controller, previous, evidence):
    """Resolve compact references using this same clean's final packets only."""
    applied = evidence['applied']
    final = [r['final'] for r in applied]
    prepared = [r['report'] for r in evidence['prepared_workers']]
    has_expert='expert' in _roles(controller._active_plan)
    flags = ['frame_source' in _expert(r) for r in prepared] if has_expert else [False]
    require(all(flags) == any(flags), 'PAIRED_COMBINED_PARTIAL_REFERENCE')
    ready = []
    for old, mid, end in zip(previous, prepared, final, strict=True):
        rank = old['rank']
        require(rank == mid['rank'] == end['rank'], 'PAIRED_COMBINED_TAIL_OWNER')
        if not has_expert:
            ready.append(mid)
            continue
        check_prefix(_expert(old), _expert(end), rank, referenced=False)
        check_prefix(_expert(mid), _expert(end), rank, referenced=all(flags))
        if all(flags):
            ep, tail = mid['branches']['expert'], end['branches']['expert']
            tracks = decode_layers(tail, rank, tail['paths'])
            packet = encode_layers(tail['epoch'], rank, tail['paths'],
                                   [t[:len(ep['records'])] for t in tracks], columns=True)
            restored_ep = dict(ep, frames=packet['frames'])
            del restored_ep['frame_source']
            mid = dict(mid, branches=dict(mid['branches'], expert=restored_ep))
        ready.append(mid)
    replay_status(controller, ready, evidence['combined'])
    replay_status(controller, final, evidence['combined'])
    checked = [dict(r, final=dict(r['final'])) for r in applied]
    require(product.finish(controller, checked) == evidence['combined'], 'PAIRED_COMBINED_CLEAN')
    if 'qsa' not in _roles(controller._active_plan):
        return dict(qsa_applicable=False,expert_prefix_verified=True)
    return saturation_review.qsa_tail(*([r['branches']['qsa'] for r in stage]
                                         for stage in (previous, ready, final)),
                                      [x['replica']['engine'] for x in controller.identity])


def cycle(doc, case, program, owners):
    label, _ = case.commands(program)
    apis, ids = [case.view], case.view['identity']
    name, public = case.row['internal'], case.row['public']
    opened = doc(label+'-open')
    active, ev = opened['active_key'], opened['evidence']
    key, operation = active['key'], ev['operation']
    require(key == [owners.service, active['owner'], key[2], name] and active['name'] == name
            and ev['site'] == active['site'] == product.site(name) and ev['discovery'] == case.sites
            and ev['readers'] == case.readers and ev['permit'] == case.grant['sha256'],
            'PAIRED_COMBINED_OPEN')
    before = switch(opened, key, apis, 'enable', case.grant)
    case.verify_prepared(ev['drained'], owners)
    controller = SimpleNamespace(identity=ids, members=owners.members, owners=owners, current=active,
                                 held=ev['drained'], active_discovery=case.sites, _active_plan=case.plan)
    start = ev['combined']
    has_expert='expert' in _roles(case.plan)
    counters=('qsa_reads','qsa_changed_reads')
    if has_expert:
        counters+=('expert_reads','expert_changed_calls','expert_pairs','remote_to_idle')
    require(start['key'] == key and start['operation'] == operation and start['binding'] == case.ticket
            and start['missing'] == case.readers['missing'] and start['effective_tokens'] == 0
            and [v['rank'] for v in start['members']] == list(owners.members)
            and all(set(v)=={'rank',*counters} and not any(v[k] for k in counters) for v in start['members']), 'PAIRED_COMBINED_INITIAL')
    old, waves, count = None, [], 0
    for i, indices in enumerate(paired_images.waves(case.row['task'], name)):
        count += len(indices)
        query = doc(f'{label}-query-{i}')
        case.listing(query, 'query', active)
        rows = []
        for item in query['ranks']:
            value = item['value']
            require(value['owner'] == active['owner'] and value['request_count'] == count
                    and value['request_count_source'] == 'api_completed_since_enable',
                    'PAIRED_COMBINED_REQUESTS')
            active_report(value['report'],active,item['rank'],plan=case.plan)
            rows.append(value['report'])
        observation = wave(controller, rows, query['combined'], old, count)
        require(observation['tokens'] > (waves[-1]['tokens'] if waves else 0),
                'PAIRED_COMBINED_NO_BUSINESS')
        old = rows
        waves.append(observation)
    cleaned = doc(label+'-clean')
    after = switch(cleaned, key, apis, 'disable', case.grant)
    stop = cleaned['evidence']
    require(stop['site'] == ev['site'] and stop['readers'] == case.readers and stop['operation'] != operation
            and sum(after)-sum(before) == count and all(a >= b for a, b in zip(after, before, strict=True)),
            'PAIRED_COMBINED_TRAFFIC')
    tail = restored(controller, old, stop)
    last = waves[-1]
    if last['schedule_complete']:
        require(all(last['requests_by_engine']), 'PAIRED_COMBINED_SECOND_DOMAIN_MISSING')
    elif has_expert:
        require(all(r['branches']['expert']['stream'][0]['local_tokens']>0 for r in old),
                'PAIRED_COMBINED_SECOND_DOMAIN_MISSING')
    require(('qsa' not in _roles(case.plan) or all(m['qsa_changed_reads']>0 for m in last['members']))
            and (not has_expert or any(m['expert_changed_calls'] > 0 for m in last['members'])),
            'PAIRED_COMBINED_COVERAGE')
    if not has_expert:
        require(not any(last['missing_qsa_by_rank']) and all(
            item['outcomes']['cross_changed']>0 for item in last['qsa']),'PAIRED_SCALE_DECODE')
    baseline, on, off = (doc(label+'-'+k) for k in ('base', 'wave-0', 'restored'))
    mode=case.row['operation']['mode']
    scope = {'previous':'bound_borrowed_inputs','transfer':'bound_consumer_scales',
             'previous_scale':'bound_shared_scale_edges'}.get(
        mode,'bound_visible_producers')
    if mode=='transfer':
        for changes,member in zip(last['changed_by_path'],last['members'],strict=True):
            if member['expert_pairs']:
                require(all(sum(x[role] for x in changes.values())>0 for role in ('w13','w2')),
                        'PAIRED_SCALE_TRANSFER_READERS')
    return dict(program=program, variant=name, public=public, generation=key[2],
                operation=[operation, stop['operation']], binding=case.ticket,
                execution_scope=scope, uncovered=case.readers['missing'],
                waves=waves, tail=tail, states_restored=True, qualification_granted=False,
                full_replay=all(w['full_replay'] for w in waves),
                changed=[x['tokens'] != y['tokens'] for x, y in zip(baseline, on, strict=True)],
                restored_equal=[x['tokens'] == y['tokens'] for x, y in zip(baseline, off, strict=True)])


def persistent_startup(view, checked, census, owners, implementation, *, need=require):
    """Replay the additional identity reports. A missing historical section supplies no bindings."""
    from dcatpfi_tools import service_combined
    expected = {e['name']: e for e in checked['read_only'] if e['state'] == 'startup_read_only'}
    if 'persistent_startup' not in view:
        return dict(recorded=False, by_name={n: dict(binding=None, executable=False,
                    reason='STARTUP_NOT_RECORDED') for n in expected})
    receipt = view['persistent_startup']
    manifest = checked['manifest']
    need(expected and type(receipt) is dict and receipt.get('schema') == 'persistent-startup.1'
         and receipt.get('run') == owners.service and receipt.get('api_boot') == view['api_boot']
         and receipt.get('implementation') == implementation and receipt.get('manifest') == manifest
         and receipt.get('executable') is False and receipt.get('restart_authorized') is False,
         'PERSISTENT_STARTUP_IDENTITY')
    workers = receipt.get('workers')
    need(type(workers) is list and len(workers) == len(owners.members)
         and all(type(w) is dict and w.keys() == expected.keys() for w in workers),
         'PERSISTENT_STARTUP_ROSTER')
    summaries = {}
    for name, contract in expected.items():
        rows = [w[name] for w in workers]
        for row, identity in zip(rows, view['identity'], strict=True):
            need(type(row) is dict and type(row.get('rank')) is int and row['rank'] == identity['rank']
                 and row.get('boot') == identity['boot'], 'PERSISTENT_STARTUP_MEMBER')
            if 'reason' in row:
                need(row.keys() == {'rank', 'boot', 'reason'} and type(row['reason']) is str
                     and row['reason'], 'PERSISTENT_STARTUP_REASON')
                continue
            need(row.get('name') == name and row.get('run') == owners.service
                 and type(row.get('engine')) is int and row['engine'] == identity['replica']['engine']
                 and row.get('projection_inventory', {}).get('manifest') == manifest
                 and set(row.get('sites', {})) == {contract['routed']['name']},
                 'PERSISTENT_STARTUP_SITE')
        summary = service_combined.assess_persistent(rows, owners, view['identity'], census, name)
        need(summary['recovery'] == contract['recovery'] and all(summary[k] is False for k in
             ('calls_observed', 'restart_authorized', 'executable', 'qualification_granted',
              'counts_as_online_clean')), 'PERSISTENT_STARTUP_POLICY')
        if any('reason' in r for r in rows):
            need('binding' not in summary, 'PERSISTENT_STARTUP_INCOMPLETE')
        else:
            # assess_persistent runs the same all-member W8/W4 preflight as the live controller.
            need(summary.get('binding') and summary.get('manifest') == manifest
                 and summary.get('version') == contract['linear']['version'], 'PERSISTENT_STARTUP_PROOF')
        summaries[name] = summary
    return dict(recorded=True, by_name=summaries)
