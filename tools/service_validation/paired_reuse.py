"""Replay historical dev179-only comparisons. No imports from historical wheels.

This audit is scoped to the pinned blue reports. It joins each reviewed recipe,
actual argv and service generation to both ranks of its own archive. It cannot
approve a port, infer an unobserved consumer or turn a control into an OFF run.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from .contract_trace import digest, need, unique
from .ep_route_contrast import prefill, contrast
from .paired_native_control import _point
from .receipt_impact import load, wheels

PINS = {
    'paired-impact-dev179a': '80897df7f550e90250be408ef4a744726ac790a3bb35f6ba431b990f9fd86bb6',
    'vocab-history-dev175': '18b7e9249520627d06f1378de30195c11b695af477d7775bd799437f6761141c',
    'qprod170m-contrast': '51795dcc2c58e79db98e0ebbb596bb910d29f9e5f4c7d094bffc86c0dee7f73d',
    'paired-review-delta-dev179': '2dc0debdb15bc864008d4df414f4e1e49bbfb8577deb1bbb2fbfab6ed38237b6',
    'paired-text-history-dev179': '0753e13ed1bd8e06a034e62bde1856574024e18e05ceb456cc666ddffc3f4c3a',
    'paired-recipes-dev179': '1b1d539130b8b95d5e9e5f5b370bbfa9b4e40b8f6bb5b6d651185721678603fd',
}
PROGRAMS = ('dcat', 'dcatpfi-registry')
CONTROL_INPUT = '926ad4c29d1c94bb58d4c6cc2520cfc8773373671d86daa5e047f5cdbf25ad30'
CONTROL_PREFIX = '3ce828f09ae0bfc07525f9a7605fa1193bc45a91522e73cfc742bf6801815a61'


def checked(path, expected):
    data = path.read_bytes()
    need(sha256(data).hexdigest() == expected, 'CHANGED_INPUT:' + path.name)
    return json.loads(data)


def exact(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def route_point(sample, group, anchor, ordinal):
    """Follow the sole source request. Require the original engine, boots and no padding counted."""
    first = group[0]
    engine = anchor['engine']
    pos = anchor['n'] + ordinal - 1
    members = [(m['run'], m['rank'], m['boot'], m['tp'], m['column'], m['ep']) for m in group]
    need(members == anchor['members'] and first['step'] == anchor['step'] + ordinal
         and first['branch'] == 'AllGather' and first['layer'] == 0
         and first['valid_rows'] == first['valid_by_engine'][engine] == 1
         and sum(first['valid_by_engine']) == 1 and len(sample['tokens']) > ordinal, 'DECODE_DOMAIN')
    offset = engine * first['extent']
    for i, row in enumerate(group):
        src = [x for x in row['source'] if x is not None]
        need(src == ([[anchor['request'], 0, pos, first['score_rows'][offset]]] if i == engine else [])
             and (not src or row['source'][0] == src[0]), 'DECODE_SOURCE')
    return dict(anchor, n=1, extent=first['extent'], step=first['step'],
                before=first['before_scores'], operand=first['selector_input'],
                rows=[first['score_rows'][offset]], selected=[first['ids'][offset]],
                weights=first['selected_weights'])


def paired_decode(samples, steps, baseline):
    """Single-request contrast after prefill, limited to the common generated prefix."""
    anchors = [prefill(s, g[0]) for s, g in zip(samples, steps, strict=True)]
    initial = contrast(*anchors)
    need(initial['comparable'] and all(exact(baseline[k], v) for k, v in initial.items()),
         'PREFILL_CONTRAST')
    need(len(samples[0]['tokens']) == len(samples[1]['tokens']) == len(steps[0]) == len(steps[1]),
         'DECODE_SPAN')
    observations = []
    blocked = None
    for i in range(1, len(steps[0])):
        if samples[0]['tokens'][:i] != samples[1]['tokens'][:i]:
            blocked = 'PREFIX_DIVERGED'
            break
        points = [route_point(s, g[i], a, i) for s, g, a in zip(samples, steps, anchors, strict=True)]
        result = contrast(*points)
        if not result['comparable']:
            blocked = result['reason']
            break
        observations.append(dict(position=anchors[0]['n'] + i - 1, prefix=samples[0]['tokens'][:i],
            gate=points[0]['before'], operand=points[1]['operand'], ids=[p['selected'][0] for p in points],
            membership=result['membership'], order_only=result['order_only'],
            weights_differ=result['weights_differ']))
    return dict(engine=anchors[0]['engine'], prompt=anchors[0]['prompt'], prefill=initial,
                decode=observations, blocked=blocked, off_control=False, output_attribution=False)


def route_pair(doc, program, baseline):
    """The intervention in the control is downstream of the observed selector."""
    samples, steps, placements = [], [], set()
    for mode in ('expert_overflow', 'router_round'):
        prefix = 'device/' + ('dcat' if program == 'dcat' else 'cfe') + '-' + mode + '-'
        sample, = doc(prefix + 'wave-0')
        samples.append(sample)
        query = doc(prefix + 'query-0')
        reports = [r['value']['report'] for r in query['ranks']]
        placements.update(r['placement'] for r in reports)
        active = []
        for group in zip(*(r['records'] for r in reports), strict=True):
            first = group[0]
            need(all(all(row[k] == first[k] for k in ('step', 'active', 'valid_rows', 'valid_by_engine',
                'score_rows', 'ids', 'before_scores', 'selector_input', 'logical', 'selected_weights',
                'logical_sets', 'extent', 'layer', 'branch', 'producer')) for row in group), 'SELECTOR_PEERS')
            if first['valid_rows']:
                need((first['before_scores'] == first['selector_input']) == (mode == 'expert_overflow'),
                     'SELECTOR_ROLE')
                active.append(group)
        steps.append(active)
    need(len(placements) == 1, 'PLACEMENT')
    return paired_decode(samples, steps, baseline)


def released(start, closed, idle):
    key = start['active_key']['key']
    need(closed['recovery_proven'] is True and closed['active_key'] is idle['active_key'] is None
         and idle['service'] == key[0] and not idle['inflight'] and len(start['ranks']) == 2,
         'SERVICE_RECOVERY')
    boots = []
    for opening, end, audit, identity in zip(start['ranks'], closed['ranks'], idle['ranks'],
                                               idle['identity'], strict=True):
        need(opening['rank'] == end['rank'] == audit['rank'] == identity['rank']
             and opening['boot'] == end['boot'] == identity['boot']
             and all([v[k] for k in ('service','owner','generation')] == key[:3] for v in (opening, end)),
             'SERVICE_ORIGIN')
        need(opening['binding_verified'] is opening['ok'] is end['ok'] is audit['ok'] is True
             and all(end[k] is True for k in ('bytes_verified','restored','synchronized','idle_audit'))
             and all(type(end[k]) is int and end[k] == 0 for k in ('bindings','hooks','owners','leases'))
             and audit['value']['owner'] is None and audit['value']['report']['idle'] is True
             and audit['value']['report']['pins'] == 0, 'SERVICE_UNDO')
        boots.append(end['boot'])
    need(len(set(boots)) == len(boots) and len({r['rank'] for r in start['ranks']}) == len(boots),
         'DUPLICATE_IDENTITY')
    return boots


def control_pair(before, after, legacy):
    """Keep the first and any additional controls separate, never substitute inputs."""
    if legacy:
        need(before['prompts'] == after['prompts'], 'PROMPT_DRIFT')
        left, right = before['tokens'], after['tokens']
        indices = list(range(len(left)))
    else:
        def keys(records):
            return [(r['index'],r['input_sha256']) for r in records]
        need(keys(before) == keys(after), 'PROMPT_DRIFT')
        indices = [r['index'] for r in before]
        left, right = ([x['tokens'] for x in rows] for rows in (before,after))
    need(left and all(left) and all(right) and len(indices)==len(set(indices)), 'EMPTY_RESPONSE')
    pairs = []
    for order, (i,a,b) in enumerate(zip(indices,left,right,strict=True)):
        offset = None if a==b else next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        record = dict(index=i, equal=a==b, first=offset)
        if offset is not None:
            record.update(prefix=a[:offset], before=a[offset:offset+1], after=b[offset:offset+1])
        if not legacy and before[order]['input_sha256']==CONTROL_INPUT:
            points = []
            for item in (before[order],after[order]):
                point = _point(item,2)
                points.append(point if point['prefix_sha256']==CONTROL_PREFIX and point['position']==30
                              else dict(excluded='OTHER_PREFIX_OR_POSITION'))
            record.update(input_sha256=CONTROL_INPUT, history_only=points)
        pairs.append(record)
    return pairs


def endpoint(doc, row, export, program, record, legacy):
    if legacy:
        prefix = 'device/attempt-0/' + row['identity']['mode'] + ('-dcat/' if program == 'dcat' else '-cfe/')
        queries = len(record['ranks'][0]['increments'])
    else:
        prefix = record['source_prefix']
        queries = len(record['waves'])
    expected = export['dcat' if program == 'dcat' else 'registry']
    changed_argv = {}

    def operation(label, action):
        call = doc(prefix + label + '-command')
        response = doc(prefix + label)
        argv = call['argv']
        need(call['exit'] == response['exit_code'] == 0 and argv[0] == program
             and response['public_name'] == row['public'], 'COMMAND:' + prefix + label)
        if argv != expected[action]:
            need(legacy and (argv == [program, ' '.join(expected[action][1:])] or
                 argv == [program, action, row['public']]), 'COMMAND_DRIFT:' + prefix + label)
            changed_argv[action] = argv
        return response

    start = operation('open','enable')
    binding = start['active_key']
    need(binding['name'] == row['internal'] and {k:v for k,v in start['command'].items()
         if k in ('layers','module_glob') and v is not None} == row['scope'], 'WRONG_SCOPE')
    closed = operation('close' if legacy else 'clean','disable')
    idle = doc(prefix + 'idle')
    boots = released(start, closed, idle)
    previous = []
    events = []
    reductions = []
    last = None
    for wave in range(queries):
        response = operation('query-' + str(wave),'status')
        need(response['active_key'] == binding and response['identity'] == idle['identity'], 'QUERY_ID')
        current, deltas = [], []
        orders = []
        for i, (member, identity) in enumerate(zip(response['ranks'], idle['identity'], strict=True)):
            value = member['value']
            recipe = value['recipe']
            need(member['rank'] == identity['rank'] and member['ok'] is True and value['owner'] == binding['owner']
                 and recipe['name'] == row['internal'] and recipe['row'] == row['parent']['row']
                 and all(exact(recipe[k], row['identity'][k]) for k in ('mode','semantic_version','gain'))
                 and recipe.get('primitive_id') in (None,row['identity']['primitive_id'])
                 and (last is None or exact(recipe,last)), 'RECIPE_OR_READER')
            last = recipe
            report = value['report']
            counters = report['attempts']
            need(not report.get('first_failure') and not counters['failed']
                 and all(type(v) is int and v >= 0 for v in counters.values()), 'FAILED_READ')
            if not legacy:
                need(dict(counters, readers=report['readers'], reader=report.get('reader'))
                     == record['waves'][wave][i], 'PRIOR_COUNTS')
            else:
                expected_rank = record['ranks'][i]
                need(report['reader'] == expected_rank['reader'] and expected_rank['rank'] == member['rank']
                     and counters['consumed'] == sum(expected_rank['increments'][:wave+1]), 'HEAD_GATHER')
                if 'order_deltas' in expected_rank:
                    reduction = report['reduction']
                    need(reduction['accumulator_dtype'] == reduction['partial_dtype'] == 'torch.bfloat16'
                         and reduction['groups'] == row['identity']['gain'], 'ORDER_PRECISION')
                    stats = {k:reduction[k] for k in ('order_deltas','baseline_deltas','tree_deltas',
                                                      'output_deltas','reverse_received_rows')}
                    if wave == queries-1:
                        need(all(stats[k] == expected_rank[k] for k in stats if k in expected_rank),
                             'ORDER_TOTAL')
                    orders.append(stats)
            delta = [counters[k] - (previous[i][k] if previous else 0) for k in ('hits','consumed')]
            need(min(delta) >= 0, 'COUNTER_RESET')
            current.append(counters)
            deltas.append(delta)
        previous = current
        events.append(deltas)
        if orders:
            reductions.append(orders)
    need(any(c['hits'] and c['consumed'] for c in previous), 'NO_HIT')
    controls = {'base':control_pair(doc(prefix+'base'), doc(prefix+'restored'), legacy)}
    if legacy:
        need(record['off_token_difference'] == any(not r['equal'] for r in controls['base']), 'OFF_CHECK')
    else:
        need(binding['key'][2] == record['generation'] and record['bytes_verified'] and record['audit'],
             'PRIOR_STAGE')
        for i in range(1,queries):
            pair = [doc(prefix+'paired-'+k+'-'+str(i), optional=True) for k in ('base','restored')]
            if pair != [None,None]:
                need(all(pair),'INCOMPLETE_PAIR')
                controls['paired-'+str(i)] = control_pair(*pair,False)
    return dict(prefix=prefix, generation=binding['key'][2], boots=boots, site=binding['site'],
                consumer=last['consumer'], adapter=last['adapter_version'], restore=last['restore'],
                primitive_id_in_reply=last.get('primitive_id'), historical_argv_difference=changed_argv,
                query_hit_consume_delta=events, bytes_and_idle_verified=True, controls=controls,
                **(dict(reduction_cumulative=reductions) if reductions else {}))

def evidence(path, expected):
    need(digest(path) == expected, 'ARCHIVE_SHA:' + path.parent.name)
    data = {}
    with tarfile.open(path, mode='r|gz') as stream:
        for member in stream:
            key = member.name
            if not key.endswith('.json') or not key.startswith(('device/cfe-', 'device/dcat-',
                    'device/attempt-0/', 'device/release.json')):
                continue
            if not key.endswith(('open.json','clean.json','close.json','idle.json','release.json',
                                 'base.json','restored.json','wave-0.json','-command.json')) and not any(
                                 s in key for s in ('query-','paired-base-','paired-restored-')):
                continue
            need(member.isfile() and key not in data, 'ARCHIVE_MEMBER')
            data[key] = stream.extractfile(member).read()
    release = json.loads(data['device/release.json'])
    need(release['exit'] == 0 and release['removed'] is True, 'NOT_RELEASED')
    def doc(name, optional=False):
        if optional and name+'.json' not in data:
            return None
        return json.loads(data[name+'.json'])
    return doc


def review(folder, root):
    docs = {k:checked(folder / (k+'.json'),v) for k,v in PINS.items()}
    impact = docs['paired-impact-dev179a']
    current = impact['wheel']
    inputs = impact['inputs']
    prior = checked(folder/'paired-prior-dev179a.json', inputs['paired-prior-dev179a.json'])['runs']
    export = checked(folder/'paired-binding-dev179.json', inputs['paired-binding-dev179.json'])
    key = lambda item: (item['task'],item['public'])
    commands = unique(impact['commands'],key,'COMMAND')
    exports = unique([r for d in export['exports'] for r in d['commands']],key,'EXPORT')
    selected = {tuple(k) for k in impact['summary']['prior_blue_only']}
    need(len(selected) == 22 and len(commands) == 44 and commands.keys() == exports.keys(), 'SCOPE')
    heads = unique(docs['vocab-history-dev175']['windows'].items(),lambda x:x[1]['public'],'HEAD')
    sources = defaultdict(list)
    for k in sorted(selected):
        row = commands[k]
        for ref in row['receipts']:
            need(ref['wheel'] != current and ref['version'] == row['identity']['semantic_version'],
                 'WRONG_HISTORY')
            legacy = ref['original_join'] is None
            if legacy:
                run, info = heads[row['public']]
                need(info['archive'] == ref['archive'] and info['installed_wheel'] == ref['wheel']
                     and info['row'] == row['parent']['row'] and info['primitive'] == row['identity']['mode'],
                     'LEGACY_VERSION')
                original = info['review']
                records = [info['modes'][p] for p in ('dcat','cfe')]
            else:
                original = prior[ref['source']]['review_sha256']
                run = ref['source'].split('-')[0]
                view = prior[ref['source']]
                need(view['task'] == k[0] and view['archive'] == ref['archive']
                     and view['wheel'] == ref['wheel'], 'PREVIOUS_RUN')
                item, = [x for x in view['combinations'] if x['public'] == k[1]]
                records = [next(c for c in item['cycles'] if c['program'] == p) for p in PROGRAMS]
            label = run + '-review.json' if legacy else ref['source']
            sources[run].append((row,ref,legacy,label,original,records))
    old = {x[1]['wheel'] for v in sources.values() for x in v}
    paths = wheels([root], old | {current})
    files = {k:load(v,k)[1] for k,v in paths.items()}
    modules, views, cases, route = {}, {}, [], {}
    for run, work in sorted(sources.items()):
        _, base, _, label, original, _ = work[0]
        checked(folder/label,original)
        doc = evidence(root/('dcat-blue-1215-service-'+run)/'evidence.tar.gz',base['archive'])
        artifact = base['wheel']
        views[run] = dict(review=label, review_sha256=original, archive=base['archive'], wheel=artifact,
                          wheel_name=paths[artifact].name, released=True)
        for row,ref,legacy,_,_,records in work:
            need(ref['archive'] == base['archive'] and ref['wheel'] == artifact, 'MIXED_RUN')
            calculation = row['sources']['calculation']
            for name in calculation:
                module = impact['candidate_functions'][name]['file']
                need(files[artifact][module] == files[current][module], 'CALCULATION_CHANGED:'+name)
                modules[module] = files[current][module]
            replies = {p:endpoint(doc,row,exports[key(row)],p,record,legacy)
                       for p,record in zip(PROGRAMS,records,strict=True)}
            left,right = replies.values()
            need(left['boots'] == right['boots'] and left['generation'] != right['generation']
                 and all(left[k] == right[k] for k in ('site','consumer','adapter','restore')),
                 'MIXED_ENDPOINTS')
            cases.append(dict(task=row['task'],public=row['public'],row=row['parent']['row'],
                          primitive=row['identity']['primitive_id'],version=ref['version'],window=run,
                          tp=prior[label]['tp'] if not legacy else [doc(left['prefix']+'idle')['identity'][0]['tp']],
                          computation=calculation, recovery=row['recovery'], filter=row['scope'], entries=replies))
        if run == 'qprod170m':
            control = docs['qprod170m-contrast']
            need(control['archive'] == base['archive'] and control['wheel'] == artifact,'ROUTE_REFERENCE')
            for program in PROGRAMS:
                result, = [r for r in control['comparisons'] if r['program'] == program and r['wave'] == 0]
                route[program] = route_pair(doc,program,result)
    return dict(schema='blue-paired-reuse.dev179.1',tool=digest(Path(__file__)),references=PINS,
                candidate=current,prior_combinations=len(selected),windows=views,records=cases,
                calculation_modules=modules,selector_contrast=route,devices_used=False,actual_84=False,
                field_elf_proven=False,qualification_granted=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('service20',type=Path)
    parser.add_argument('archive_root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    report = review(args.service20,args.archive_root)
    with args.output.open('x',encoding='utf-8',newline='\n') as out:
        json.dump(report,out,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)
        out.write('\n')
