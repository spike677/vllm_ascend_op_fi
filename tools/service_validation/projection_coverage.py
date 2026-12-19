"""Join archived, independently reviewed projection trials by exact scope.

This is an offline evidence index. A pair is local to a run, selection,
contract version and installation. No merge grants product or field status.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

from fault_injection.b3.service_projection_plan import contract_rows
from tools.service_validation.expert_observations import observe

PROGRAMS = ('dcat', 'dcatpfi-registry')


def require(ok, label):
    if not ok:
        raise ValueError('PROJECTION_INDEX_' + label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compare(first, on, restored):
    """The driver deliberately changes later prompts to exercise continuity."""
    def index(records):
        by_key = {(r['input_sha256'], r['index']): r for r in records}
        require(len(by_key) == len(records) > 0, 'CHOICE')
        return by_key

    base, work, off = map(index, (first, on, restored))
    require(base.keys() == work.keys() == off.keys(), 'PROMPT')
    out = []
    for key, b in base.items():
        w, end = work[key], off[key]
        require(all(isinstance(x['tokens'], list) and x['tokens'] for x in (b, w, end)), 'TOKENS')
        def text_delta(x):
            if all(isinstance(v.get('text'), str) and v['text'] for v in (b, x)):
                return b['text'] != x['text']
            return None
        out.append(dict(input=key[0], index=key[1],
                        on_token_changed=b['tokens'] != w['tokens'],
                        off_token_changed=b['tokens'] != end['tokens'],
                        on_text_changed=text_delta(w),
                        off_text_changed=text_delta(end)))
    return out


def shared_effect(read, waves, result, *, shared_slots=None):
    """Use the first consumed change, independently for each signed cycle.

    A query is a delta over all requests in this wave. Even when its inputs
    match B and D, it cannot assign a particular changed row to a choice.
    """
    def identity(records):
        keys=[]
        for row in records:
            choices=row['response']['choices']
            require(len(choices)==1 and type(choices[0]['index']) is int
                    and choices[0]['index']==0 and choices[0]['token_ids']==row['tokens']
                    and row['tokens'], 'SHARED_CHOICE')
            keys.append((row['input_sha256'],row['index'],choices[0]['index']))
        require(keys and len(set(keys))==len(keys), 'SHARED_REQUESTS')
        return keys

    references=result.get('shared_reference_waves',[])
    require(type(references) is list and len(set(references))==len(references)
            and all(type(i) is int and 0<i<len(waves) for i in references), 'SHARED_REFERENCES')
    first=None
    for i,wave in enumerate(waves):
        for hit,call,reader in zip(wave['hits'],wave['calls'],wave['readers'],strict=True):
            require(all(type(n) is int for n in (hit,call,reader)) and 0<=hit<=call<=reader,
                    'SHARED_DELTA')
        if first is None and any(wave['hits']):
            first=i
    proof=dict(first_consumed_wave=first,per_request_attribution=False,comparison=None)
    if shared_slots is not None:
        # A changed scale alone can increment a query. For the expert
        # comparison require a slot whose code and scale both changed.
        joint=shared_slots['first_joint_read']
        first=None if joint is None else joint['wave']
        proof['first_joint_wave']=first
        if first is None:
            return dict(proof,status='NO_JOINT_CHANGE')
        require(0 <= first < len(waves) and waves[first]['hits'][joint['destination_index']] > 0,
                'SHARED_JOINT_WAVE')
    if first is None:
        return dict(proof,status='NOT_TRIGGERED')
    wave=waves[first]
    work=read('wave-'+str(first))
    keys=identity(work)
    require(len(keys)>1,'SHARED_SINGLE_REQUEST')
    proof.update(hits=wave['hits'],consumed=wave['calls'],readers=wave['readers'],
                 requests=[dict(input=d,index=k,choice=c) for d,k,c in keys])
    if first in references:
        baseline,restored=[read('shared-'+phase+'-'+str(first)) for phase in ('base','restored')]
        require(identity(baseline)==keys==identity(restored),'SHARED_CONTROL_MISMATCH')
    else:
        baseline,restored=read('base'),read('restored')
        if not identity(baseline)==keys==identity(restored):
            return dict(proof,status='NO_MATCHING_CONTROLS')
    return dict(proof,status='MATCHED_INPUTS',comparison=compare(baseline,work,restored))


def check_pair(cycles, contract):
    require(len(cycles) == 2 and {c['program'] for c in cycles} == set(PROGRAMS), 'ENTRIES')
    require(len({c['scope'] for c in cycles}) == 1
            and cycles[0].get('target_filter')==cycles[1].get('target_filter'), 'SCOPE')
    for c in cycles:
        require(c['variant'] == contract['name'] and c['public'] == contract['public']
                and c['version'] == contract['version'] and not c['qualification_granted'], 'VARIANT')
        require(c['states_restored'] is True and c['waves'], 'RESTORE')
        ranks = len(c['calls'])
        require(ranks > 0 and len(c['distribution']) == ranks, 'MEMBERS')
        for key in ('hits', 'readers', 'calls'):
            increments = [w[key] for w in c['waves']]
            require(all(len(row) == ranks and all(type(n) is int and n >= 0 for n in row)
                        for row in increments), 'INCREMENTS')
            require([sum(col) for col in zip(*increments)] == c[key], 'TOTAL')
        require(all(h <= used <= reads for h, used, reads in
                    zip(c['hits'], c['calls'], c['readers'], strict=True)), 'READER')
        require(c['both'] == all(c['hits']), 'MEMBER_HITS')
    return all(c['both'] and c['persistent'] and c['change_on_all_paths'] for c in cycles)


def worker_checks(clean, workers, generation, run, name):
    require([row['rank'] for row in clean] == [w['rank'] for w in workers] and clean, 'CLEAN_GROUP')
    for rec, w in zip(clean, workers, strict=True):
        require(rec['boot'] == w['boot'] and rec['generation'] == generation
                and rec['name'] == name and rec['service'] == run, 'WORKER')
        require(all(rec[k] is True for k in ('ok','bytes_verified','idle_audit','restored','synchronized'))
                and all(rec[k] == 0 for k in ('hooks','leases','bindings','owners'))
                and rec['binding'] is None and rec['report'] == dict(idle=True, pins=0), 'AUDIT')


def traffic_summary(cycle, workers, topk, experts):
    """Account by actual DP source and destination. Only valid expert slots count."""
    rows = cycle['distribution']
    origins = cycle.get('source_tokens')
    if origins is None:
        origins = cycle['waves'][-1]['tokens']  # W13 snapshot receipts store cumulative totals.
    require(type(topk) is int and topk > 0 and type(experts) is int and experts >= topk,
            'ROUTE_GEOMETRY')
    require([r['rank'] for r in rows] == [w['rank'] for w in workers]
            and len(rows) == len(origins) and len(rows) > 1
            and all(type(v) is int and v >= 0 for v in origins), 'ROUTE_GROUP')
    # This receipt type is specific to one ordered TP1 worker per DP source.
    require(all(w['tp'] == [w['rank']] and w['replica']['engine'] == i
                and w['replica']['dp'] == [m['rank'] for m in workers]
                for i, w in enumerate(workers)), 'ROUTE_TP')
    assigned, seen = set(), set()
    remote = idle = 0
    for i, record in enumerate(rows):
        vector = record['from_engine']
        require(len(vector) == len(origins) and all(type(v) is int and v >= 0 for v in vector)
                and sum(vector) == record['active_pairs'], 'ROUTE_DESTINATION')
        crossed = sum(vector) - vector[i]
        require(0 <= record['remote_to_idle'] <= crossed, 'ROUTE_IDLE')
        remote += crossed
        idle += record['remote_to_idle']
        active, unseen = record['experts_seen'], record['experts_unseen']
        owned = set(active + unseen)
        require(not assigned.intersection(owned) and len(owned) == len(active) + len(unseen)
                and len(active) <= sum(vector), 'ROUTE_PLACEMENT')
        assigned.update(owned)
        seen.update(active)
    require(assigned == set(range(experts)) and cycle['all_experts_observed'] is (seen == assigned),
            'ROUTE_EXPERTS')
    require([sum(v) for v in zip(*(r['from_engine'] for r in rows), strict=True)]
            == [n * topk for n in origins] and remote == cycle['cross_engine']
            and idle == cycle['remote_to_idle'], 'ROUTE_SOURCE')
    return dict(source_tokens=origins, active_pairs=sum(origins)*topk,
                from_other_engine=remote, to_idle_engine=idle, experts_seen=len(seen),
                experts_total=experts, by_destination=[r['from_engine'] for r in rows])


def layer_traffic(cycle, workers, dispatch, response):
    """Count each logical token once and its distinct expert routes per layer."""
    k, experts = dispatch['k'], dispatch['experts']
    paths, layers = dispatch['paths'], dispatch['layers']
    slots = dispatch['placement']['slots']
    members = dispatch['placement']['ep']
    require(dispatch['layer_axis']=='ep_stack.1' and len(paths)==len(layers)>1
            and layers==list(range(len(paths))) and paths==cycle['paths']
            and len(set(paths))==len(paths) and len(set(members))==len(members)==len(slots)
            and {w['rank'] for w in workers}==set(members), 'LAYER_AXIS')
    by_layer = []
    origins = cycle['source_tokens']
    rows = cycle['distribution']
    require(all(x['rank']==w['rank']==z['rank'] and z['value']['report']['paths']==paths
               and set(x['by_path'])==set(z['value']['report']['by_path'])==set(paths)
               for x,w,z in zip(rows,workers,response['ranks'],strict=True)), 'LAYER_MEMBER')
    for layer,path in zip(layers,paths,strict=True):
        derived = []
        for rank, item in zip(rows,response['ranks'],strict=True):
            who = rank['rank']
            piece = rank['by_path'][path]
            report = item['value']['report']['by_path'][path]
            incoming = piece['incoming']
            unseen = piece['unseen']
            require(report['orders_sha256']==piece['orders_sha256']
                    and report['remote_to_idle']==piece['remote_to_idle']
                    and report['changed']==piece['changed'] and report['active_pairs']==sum(incoming)
                    and sorted(unseen+report['experts_seen'])==sorted(slots[members.index(who)])
                    and incoming==[report['per_engine'].get(str(i),0) for i in range(len(rows))],
                    'LAYER_READER')
            derived.append(dict(rank=who, experts_seen=report['experts_seen'], experts_unseen=unseen,
                                active_pairs=sum(incoming), from_engine=incoming,
                                remote_to_idle=piece['remote_to_idle']))
        middle=dict(distribution=derived,source_tokens=origins,
                    all_experts_observed=all(not r['experts_unseen'] for r in derived),
                    cross_engine=sum(r['active_pairs']-r['from_engine'][i] for i,r in enumerate(derived)),
                    remote_to_idle=sum(r['remote_to_idle']for r in derived))
        by_layer.append(dict(layer=layer,path=path,**traffic_summary(middle,workers,k,experts)))
    require(sum(v['from_other_engine'] for v in by_layer)==cycle['stack_cross_engine']
            and sum(v['to_idle_engine'] for v in by_layer)==cycle['remote_to_idle']
            and cycle['all_experts_observed'] is all(v['experts_seen']==experts for v in by_layer),
            'LAYER_TOTAL')
    return dict(source_tokens=origins, layer_count=len(layers),
                active_pairs=sum(v['active_pairs'] for v in by_layer),
                from_other_engine=cycle['stack_cross_engine'], to_idle_engine=cycle['remote_to_idle'],
                by_layer=by_layer)


def replica_readers(cycle, workers, dispatch, response, *, owners=None):
    from tools.service_validation.replica_projection_review import replica_readers as review
    return review(cycle,workers,dispatch,response,owners=owners)


def traffic_receipts(review, opened, cleaned):
    """The exported request counts must be those of the original API barriers."""
    for field, record in (('counts_before', opened), ('counts_after', cleaned)):
        evidence = record['evidence']
        rows = evidence['after']
        counts = review[field]
        require(type(counts) is list and bool(counts) and
                set(rows) == {str(i) for i in range(len(counts))}, 'TRAFFIC_COUNT')
        for i, count in enumerate(counts):
            row = rows[str(i)]
            require(type(count) is int and 0 <= count == row['accepted'] == row['complete']
                    and row['api'] == i and row['query']['operation'] == evidence['operation'],
                    'TRAFFIC_COUNT')


def completed_responses(read, run, waves, opened, cleaned):
    """Single-API dedicated chat trials only. Query values repeat per worker."""
    before, after = (r['evidence']['after']['0'] for r in (opened, cleaned))
    require(all(row['run'] == run and row['api'] == 0 and row['boot']
                and row['failed'] is False and row['inflight'] == row['unfinished'] == 0
                and type(row['complete']) is int and row['accepted'] == row['complete'] >= 0
                for row in (before, after)) and before['boot'] == after['boot']
            and before['pid'] == after['pid'], 'API_BOOT')
    seen = set()
    cumulative = []
    previous = None
    for index, wave in enumerate(waves):
        responses = read(f'wave-{index}')
        require(isinstance(responses, list) and responses, 'API_RESPONSES')
        for row in responses:
            response = row['response']
            ident = response.get('id')
            choices = response['choices']
            require(isinstance(ident, str) and ident and ident not in seen
                    and len(choices) == 1 and choices[0]['index'] == 0
                    and choices[0]['token_ids'] == row['tokens'] and row['tokens'], 'API_RESPONSE')
            seen.add(ident)
        count = len(seen)
        split = wave['engines']
        require(len(split) == 2 and all(type(n) is int and n >= 0 for n in split)
                and sum(split) == count and (previous is None or
                all(x >= y for x, y in zip(split, previous))), 'API_ENGINE_TOTALS')
        previous = split
        # entry() checks the identity, actual worker roster, lease and operation.
        ranks = read(f'query-{index}')['ranks']
        require(ranks and all(r['value'].get('request_count_source') == 'api_completed_since_enable'
                              and type(r['value'].get('request_count')) is int
                              and r['value']['request_count'] == count for r in ranks),
                'API_QUERY_COUNTS')
        cumulative.append(count)
    require(cumulative and after['complete'] - before['complete'] == len(seen), 'API_DELTA')
    return dict(frontend=before['boot'], before=before['complete'], after=after['complete'],
                cumulative=cumulative, requests=len(seen), by_engine=previous)


def entry(doc, r, c, workers, *, verify_completions=False):
    prefix = ('dcat-' if c['program'] == 'dcat' else 'cfe-') + c['public'].split('.')[-1] + '-'
    def read(name):
        return doc('device/' + prefix + name)
    opened = read('open')
    cleaned = read('clean')
    result = read('result')
    traffic_receipts(c, opened, cleaned)
    require(all(x['outcome'] == 'applied' and x['exit_code'] == 0 for x in (opened, cleaned))
            and cleaned['recovery_proven'] and cleaned['active_key'] is None, 'RESULT')
    require([x['evidence']['operation'] for x in (opened, cleaned)] == c['operation']
            and result['audit'] and result['entry'] == c['program'] and result['name'] == c['variant']
            and result['selection'] == c.get('target_filter',r['scope'])
            and not result['qualification_granted'], 'CHAIN')
    require(result['owner'] == opened['active_key'], 'OWNER')
    key = [r['run'],result['owner']['owner'],c['generation'],c['variant']]
    require(opened['active_key']['key'] == key, 'LEASE')
    sites = opened['evidence']['discovery']
    require(len(sites) == len(workers) == len(c['calls']), 'WORKERS')
    for w in workers:
        s = sites[str(w['rank'])]
        require(s['dispatch']['selection'] == c['scope']
                and s['dispatch']['manifest'] == r['manifest'], 'SELECTION')
    worker_checks(cleaned['evidence']['verify'], workers, c['generation'], r['run'], c['variant'])
    observed = set()
    routed = set()
    delta = {k:[0]*len(workers) for k in ('hits','calls','readers')}
    shared_stack = (r['protocol'] == 'q4-ep-stack'
                    and c['variant'] == 'b3.row10.batch_scale_crowding')
    cuts, prior = [], {}
    for index, wave in enumerate(c['waves']):
        response = read('query-' + str(index))
        require(response['exit_code'] == 0 and response['identity'] == workers
                and response['service'] == r['run'] and response['active_key'] == opened['active_key']
                and len(response['ranks']) == len(workers), 'QUERY')
        for j, (row, worker) in enumerate(zip(response['ranks'], workers, strict=True)):
            value = row['value']
            require(row['ok'] and row['rank'] == worker['rank']
                    and value['owner'] == key[1] and value['recipe']['name'] == key[3], 'QUERY_OWNER')
            observed.add(value['recipe']['consumer'])
            report = value['report']
            counts = report['attempts']
            if shared_stack:
                epoch, records = report['epoch'], report['records']
                prev, hashes = prior.get(j, (epoch, []))
                require(prev == epoch and records[:len(hashes)] == hashes
                        and report['steps'] == report['completed_steps'] == len(records),
                        'SHARED_PREFIX')
                if not j:
                    cuts.append(len(records))
                require(len(records) == cuts[-1], 'SHARED_RANK_STEP')
                prior[j] = epoch, records
            for rec in report.get('routes', ()):
                if isinstance(rec, dict) and 'consumers' in rec:
                    routed.update(rec['consumers'])
            require(not counts.get('failed') and not report.get('first_failure'), 'FAILED_READ')
            for field, total in [('hits', counts['hits']), ('calls', counts['consumed']),
                                 ('readers', report['readers'])]:
                delta[field][j] += wave[field][j]
                require(delta[field][j] == total, 'STEP_TOTAL')
    require(len(observed) == 1, 'READER_DRIFT')
    effects = compare(read('base'), read('wave-0'), read('restored'))
    require(c['changed'] == [x['on_token_changed'] for x in effects] and
            c['restored_equal'] == [not x['off_token_changed'] for x in effects], 'EFFECT')
    # Per-reader data is cumulative. The last query spans all preceding waves.
    primary = sites[str(workers[0]['rank'])]['dispatch']
    details = observe(r['protocol'], c['public'], response, dispatch=primary,
                      wave_boundaries=(cuts, c['waves']) if shared_stack else None)
    if c['variant']=='b3.row10.batch_scale_crowding' and r['protocol'].startswith(('q4-','qsa-')):
        details['shared_effect']=shared_effect(read,c['waves'],result,shared_slots=details.get('shared_slots'))
    if verify_completions:
        require(r['protocol'] == 'q4-dp-persistent', 'API_PROTOCOL')
        details['api_completions'] = completed_responses(read, r['run'], c['waves'], opened, cleaned)
    if details:
        details['cumulative_query'] = 'device/' + prefix + 'query-' + str(index) + '.json'
    if r['protocol'] in ('q4-dp-queries','q4-dp-scales','q4-dp-persistent'):
        owners=None
        if len(workers)>2:
            from dcatpfi_tools.service_replicas import merge_views
            from fault_injection.b3.service_snapshot_ownership import Owners
            owners=Owners.bind(merge_views(doc('device/startup')),workers)
        details['replica_readers']=replica_readers(c,workers,primary,response,owners=owners)
    if r['protocol']=='q4-dp-persistent':
        from fault_injection.b3.service_qsa_replicas import weight_subset,weight_filter,weight_paths
        layers=weight_subset(doc('in/profile')['weight_layers'])
        criteria=r['scope']
        copies=c['copied_before']
        if c['producer_mode']=='weight':
            criteria=weight_filter(layers)
            bound=weight_paths(primary,layers)
            require(len(bound)==c['binding_coverage'] and
                    set(bound).isdisjoint(copies['protected']['untouched']) and
                    c['copied_after']['protected']==copies['protected'], 'WEIGHT_CLOSURE')
        else:
            require(c['producer_mode']=='weight_scale' and 'protected' not in copies, 'SCALE_CLOSURE')
        require(c['target_filter']==primary['filter']==criteria
                and all(x['dispatch']==primary for x in sites.values()),'PERSISTENT_FILTER')
        details.update(target_filter=criteria,paths=c['binding_coverage'],snapshots=c['snapshots'],
                       copied_before=copies,copied_after=c['copied_after'])
    if r['protocol']=='q4-ep-stack':
        require('cross_engine' not in c and all(x['dispatch']==primary for x in sites.values()),
                'STACK_DISPATCH')
        details['traffic']=layer_traffic(c,workers,primary,response)
    elif 'cross_engine' in c:
        targets = [item['dispatch'] for item in sites.values()]
        first = targets[0]
        require(all(x == first for x in targets), 'ROUTE_DISPATCH')
        details['traffic'] = traffic_summary(c, workers, first['k'], first['experts'])
    return dict(program=c['program'], generation=c['generation'], operations=c['operation'],
                first_wave_hits=c['waves'][0]['hits'], **details,
                selection=c['scope'], reported_consumer=observed.pop(),
                routed_consumer_chain_members=sorted(routed),
                changes=c['hits'], consumed=c['calls'], readers=c['readers'],
                repeated=c['persistent'], all_paths_changed=c['change_on_all_paths'],
                state_restored=True, choices=effects)


def window(folder, source, *, verify_completions=False):
    """Use the reviewed per-window verdict. Verify joins against its sealed records."""
    folder, source = Path(folder), Path(source)
    raw = source.read_bytes()
    r = json.loads(raw)
    arc = folder / 'evidence.tar.gz'
    with arc.open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    require(sha == r['archive'] and r['partial_scope'] and r['dedicated']
            and not r['yellow_elf'] and not r['qualification_granted'], 'ARCHIVE')
    # Read the compressed archive forward once. Store only JSON receipts.
    with tarfile.open(arc, 'r|gz') as tar:
        blobs = {}
        for m in tar:
            if not m.isfile() or not m.name.endswith('.json'):
                continue
            require(m.name not in blobs, 'DUPLICATE')
            blobs[m.name] = tar.extractfile(m).read()

    def doc(name):
        return json.loads(blobs[name + '.json'])

    for prefix in ('device/', 'check/'):
        files = doc(prefix + 'files')
        require(all(files.get(k[len(prefix):]) == digest(v) for k, v in blobs.items()
                    if k.startswith(prefix) and k != prefix+'files.json'), 'RECEIPT')
    state = doc('device/state')
    build, profile = doc('in/build'), doc('in/profile')
    pre, capture = doc('check/precheck'), doc('check/producer-scope')
    require(build['sha256'] == r['wheel'] and profile['protocol'] == r['protocol']
            and pre['software']['sha256'] == r['implementation'] and state['model'] == r['model']
            and state['image'] == r['image'] and state['phase'] == ('FAILED' if 'interrupted' in r else 'FINISHED')
            and state['devices_used']
            and not state['qualification_granted'] and r['manifest'] == capture['manifest']
            and r['scope'] == capture['filter'], 'INSTALL')
    apis = doc('device/startup')
    require(len(apis) == profile.get('api_count', len(apis)) == 1, 'FRONTEND')
    api, = apis
    workers = api['identity']
    require([w['rank'] for w in workers] == api['members']
            and len({w['boot'] for w in workers}) == len(workers)
            and len(set(api['members'])) == len(workers) and workers, 'BOOT')
    release = doc('device/release')
    cycles = r['cycles']
    from tools.service_validation.v41_batch_review import direct_selection
    selected = direct_selection(profile, capture['contracts'])
    if 'interrupted' in r:
        from tools.service_validation.qsa_producer_review import interrupted_stack
        selected, failure = interrupted_stack(lambda key: doc('device/'+key), blobs, api,
                                             state, profile, selected)
        require(failure == r['interrupted'], 'INCOMPLETE')
    require(profile.get('exercise') == r.get('exercise'), 'EXERCISE')
    require(release == r['release'] and release['removed'] and release['exit'] == 0
            and len(cycles) == release['completed'] == 2 * len(selected)
            and [c['generation'] for c in cycles] == list(range(1, len(cycles) + 1))
            and len({op for c in cycles for op in c['operation']}) == 2*len(cycles), 'CYCLES')
    expected = {c['name']: c for c in contract_rows()}
    declared = {c['name']: c['public'] for c in capture['contracts']}
    require(declared == pre['variants'] and len(declared) == len(capture['contracts'])
            and {c['name'] for c in selected} == {c['variant'] for c in cycles}, 'DECLARED')
    pairs = []
    for contract in selected:
        name = contract['name']
        pair = [c for c in cycles if c['variant'] == name]
        complete = check_pair(pair, contract)
        meta = expected.get(name)
        equal = meta is not None and all(type(contract[k]) is type(v) and contract[k] == v
                                         for k, v in meta.items())
        pairs.append(dict(contract=contract, matches_current_contract=equal,
                          reviewed_selected_paths=complete,
                          entries=[entry(doc, r, c, workers, verify_completions=verify_completions)
                                   for c in pair]))
    require(sorted(r['dual_pass']) == sorted(p['contract']['name'] for p in pairs
                                             if p['reviewed_selected_paths']), 'REVIEW')
    fields = ('rank','boot','hardware','tp','ep','replica','profile','eager',
              'prefix','async_scheduling','capacity')
    return dict(source=source.name, review_sha=digest(raw), archive_sha=sha, run=r['run'],
                software=r['implementation'], wheel=r['wheel'], commit=build['commit'],
                model=profile['model'], model_identity=r['model'], image=r['image'],
                **({'exercise':profile['exercise']} if 'exercise' in profile else {}),
                api_count=len(apis), tp_groups=api['tp_groups'],
                **({'interrupted':r['interrupted']} if 'interrupted' in r else {}),
                workers=[{k:w[k] for k in fields if k in w} for w in workers],
                protocol=r['protocol'], selection=r['scope'], manifest=r['manifest'], pairs=pairs)


def combine(windows):
    require(len({w['run'] for w in windows}) == len({w['archive_sha'] for w in windows})
            == len(windows) > 0, 'DUPLICATE_WINDOW')
    stats = {}
    for model in sorted({w['model'] for w in windows}):
        counts = Counter()
        selected_rows = set()
        tested_variants = set()
        for w in windows:
            if w['model'] != model:
                continue
            for pair in w['pairs']:
                contract = pair['contract']
                selected_rows.add(contract['row'])
                tested_variants.add((contract['name'], contract['version']))
                counts['scoped_pairs'] += 1
                counts['selected_paths_pairs'] += int(pair['reviewed_selected_paths'])
                for c in pair['entries']:
                    counts['cycles'] += 1
                    counts['state_restored'] += int(c['state_restored'])
                    if not any(c['first_wave_hits']):
                        counts['first_wave_without_hit'] += 1
                    for x in c['choices']:
                        counts['choices'] += 1
                        for field in ('on_token_changed','off_token_changed','on_text_changed','off_text_changed'):
                            if x[field] is None:
                                counts[field+'_unavailable'] += 1
                            else:
                                counts[field] += int(x[field])
                                if field == 'on_token_changed' and not any(c['first_wave_hits']):
                                    counts['on_token_changed_without_first_wave_hit'] += int(x[field])
        stats[model] = dict(counts, distinct_rows_tested=len(selected_rows),
                            distinct_variants_tested=len(tested_variants))
    return dict(schema=2, scope='historical_selected_paths_by_run',
                qualification_granted=False, yellow_elf=False,
                stats=stats, windows=windows)

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, required=True)
    parser.add_argument('--verify-completions', action='store_true',
                        help='Require DP2 API counts on every wave of each persistent trial.')
    parser.add_argument('folders', nargs='+', type=Path)
    options = parser.parse_args()
    trials = []
    for folder in options.folders:
        tag = folder.name.rsplit('-', 1)[-1]
        trials.append(window(folder, options.reports / (tag + '-review.json'),
                             verify_completions=options.verify_completions))
    print(json.dumps(combine(trials), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
