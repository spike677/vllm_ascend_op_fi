"""Replay the actual Worker recipes of paired vision, TP and expert receipts.

These historical windows predate the multi-site projection format. Keep the
observed reader labels and installed wheel separate from today's descriptor.
This reader never imports the archive and cannot grant execution rights.
"""
import io
import json
import tarfile
import zipfile
from hashlib import sha256
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(record):
    return sha256(json.dumps(record, sort_keys=True, ensure_ascii=False,
                             separators=(',', ':')).encode()).hexdigest()


def route_cycle(cycle):
    """The owning expert can be on only one member. All members must still transmit and read."""
    hits, calls, reads = (cycle[k] for k in ('hits', 'calls', 'readers'))
    waves = cycle['waves']
    require(cycle['named_site_consumed'] is cycle['all_members_observed'] is True
            and cycle['persistent'] is cycle['states_restored'] is True
            and cycle['branch'] == 'AllGather' and cycle['semantic_version']
            and len(hits) == len(reads) == len(cycle['owned_pairs']) > 0 and calls == hits
            and all(type(h) is int and type(r) is int and 0 <= h <= r and r > 0
                    for h, r in zip(hits, reads))
            and cycle['changed_on_each_rank'] is all(hits), 'ROUTE_MEMBERS')
    for field in ('hits', 'calls', 'readers'):
        require(all(len(w[field]) == len(hits) and all(type(v) is int and v >= 0 for v in w[field])
                    for w in waves)
                and [sum(col) for col in zip(*(w[field] for w in waves))] == cycle[field],
                'ROUTE_COUNTS')
    require(sum(w['domain_changes'] > 0 for w in waves) >= 2
            and all(w['calls'] == w['hits'] and w['valid_tokens'] > 0
                    and all(h <= r for h, r in zip(w['hits'], w['readers']))
                    and 0 <= w['domain_changes'] <= w['valid_pairs']
                    and bool(w['domain_changes']) == any(w['hits']) for w in waves)
            and sum(w['domain_changes'] for w in waves) == cycle['domain_changes']
            and sum(w['valid_pairs'] for w in waves) == sum(cycle['owned_pairs']),
            'ROUTE_PERSISTENCE')


def route_observation(actual, r, cycle, ix):
    """Only used after replay of the producer, dispatch, reverse permutation and return edges."""
    binding = actual['routing_reader']
    require(binding['consumer'] == actual['consumer'] and cycle['semantic_version'] == actual['semantic_version']
            and binding['levels_or_capacity_factor'] == actual['gain']
            and r['change_unit'] == cycle['unit'] and not r['pending_join'] and not r['rejected']
            and not r['open_step'] and not r['first_failure'] and not r['recovery_required']
            and r['domain_sha256'] == cycle['domain_sha256']
            and sum(r['domain_changes']) == cycle['domain_changes']
            and r['readers'] == cycle['readers'][ix] > 0
            and r['active_pairs'] == cycle['owned_pairs'][ix]
            and len(r['changed_steps']) == cycle['calls'][ix], 'ROUTE_READERS')
    return binding['consumer']


def query_evidence(reply, cycle, software):
    """Verify the last cumulative query against its own invocation."""
    service, owner, generation, variant = reply['active_key']['key']
    require(reply['service'] == service and owner and reply['exit_code'] == 0
            and generation == cycle['generation'] and variant == cycle['variant']
            and reply['public_name'] == cycle['public']
            and reply['qualification_granted'] is False, 'QUERY_IDENTITY')
    roster = reply['identity']
    ranks = [i['rank'] for i in roster]
    require(len(ranks) == len(set(ranks)) == len(cycle['hits']) == len(cycle['calls']) > 0
            and [r['rank'] for r in reply['ranks']] == ranks, 'QUERY_MEMBERS')
    routes = 'domain_sha256' in cycle
    if routes:
        route_cycle(cycle)
    recipe = None
    rows = []
    for ix, (identity, item) in enumerate(zip(roster, reply['ranks'])):
        installed = identity['software']
        require(installed['loaded'] and 'fault_injection/b3/service_catalogue.py' in installed['loaded']
                and all(software.get(k) == v for k, v in installed['loaded'].items()), 'LOADED_SOURCE')
        require(item['ok'] is True and item['value']['owner'] == owner, 'QUERY_OWNER')
        value = item['value']
        r, actual = value['report'], value['recipe']
        if recipe is None:
            recipe = actual
        reader = route_observation(actual, r, cycle, ix) if routes else r['reader']
        require(actual == recipe and actual['name'] == variant and actual['semantic_version']
                and actual['consumer'] == reader
                and (routes or (actual['mode'] == r['mode'] and actual['gain'] == r['gain'])), 'QUERY_RECIPE')
        attempts = r['attempts']
        require(attempts['failed'] == 0 and attempts['hits'] == cycle['hits'][ix]
                and attempts['consumed'] == cycle['calls'][ix]
                and (routes or min(attempts['hits'], attempts['consumed']) > 0),
                'QUERY_CONSUMPTION')
        tp = identity['tp']
        require(len(tp) == len(set(tp)) and item['rank'] in tp and set(tp) <= set(ranks),
                'QUERY_TP')
        row = dict(rank=item['rank'], tp=tp, ep=identity['ep'], boot=identity['boot'],
                   replica=identity.get('replica'), installed=installed['sha256'],
                   loaded_count=len(installed['loaded']), reader=reader, reads=r['readers'], calls=attempts['consumed'])
        if routes:
            row.update(owned=r['active_pairs'], remote_to_idle=r['remote_to_idle'],
                       domain=r['domain_sha256'], steps=r['changed_steps'])
        elif 'sum' in cycle:
            dispatch = cycle['sum']['dispatch']
            require(dispatch['consumer'] == r['reader'] and r['sums'] == r['readers'] == attempts['consumed']
                    and dispatch['group'] == tp == r['group'] and len(tp) > 1
                    and dispatch['op'] == 'SUM' and dispatch['dtype'] == 'bf16'
                    and r['native_proven'] is False and cycle['sum']['native_proven'] is False,
                    'QUERY_SUM')
            row['sums'] = r['sums']
        else:
            # A single tower invocation can read several image spans.
            require(r['readers'] == r['visual']['images'] == cycle['images'][ix] >= attempts['consumed']
                    and r['visual']['patches'] > 0, 'QUERY_IMAGES')
            row['visual'] = r['visual']
        rows.append(row)
    by_rank = {r['rank']:r for r in rows}
    for row in rows:
        for name in ('tp','ep'):
            group = row[name]
            if group is not None:
                require(row['rank'] in group and len(group) == len(set(group))
                        and all(rank in by_rank and by_rank[rank][name] == group
                                for rank in group), 'QUERY_GROUPS')
    return dict(service=service, program=cycle['program'], generation=generation,
                variant=variant, recipe=recipe, workers=rows)


def capture(directory, report):
    """Return source observations, without assigning a mechanism grade."""
    directory = Path(directory)
    raw = (directory / 'evidence.tar.gz').read_bytes()
    proof = json.loads((directory / 'evidence.json').read_bytes())
    routes = report.get('protocol') == 'q4-ep-routes'
    if routes:
        # This protocol signs the projection plan separately from device/files.json.
        from .qsa_producer_review import review
        require(review(directory) == report, 'ROUTE_REPLAY')
    require(sha256(raw).hexdigest() == report['archive'] == proof['local_archive_sha256']
            and (routes or proof['device_manifest'] == report['manifest'])
            and report['qualification_granted'] is False, 'SOURCE_ARCHIVE')
    result = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
        members = {m.name: m for m in archive}
        require(len(members) == len(archive.getmembers()), 'ARCHIVE_DUPLICATE')

        def take(key):
            require(members[key].isfile(), 'NOT_A_FILE')
            return archive.extractfile(members[key]).read()

        if routes:
            require(sha256(take('device/files.json')).hexdigest() == proof['device_manifest'],
                    'ROUTE_MANIFEST')
        build = json.loads(take('in/build.json'))
        wheel = take('in/' + build['wheel'])
        require(sha256(wheel).hexdigest() == report['wheel'] == build['sha256']
                and sha256(take('in/inputs.json')).hexdigest() == (proof['inputs'] if routes else report['inputs']),
                'SOURCE_BUILD')
        with zipfile.ZipFile(io.BytesIO(wheel)) as package:
            names = package.namelist()
            require(len(names) == len(set(names)), 'WHEEL_DUPLICATE')
            files = {k: sha256(package.read(k)).hexdigest() for k in names}
        for cycle in report['cycles']:
            require(('domain_sha256' in cycle) == routes, 'ROUTE_SCHEMA')
            prefix = {'dcat': 'dcat', 'dcatpfi-registry': 'cfe'}[cycle['program']]
            name = cycle['public']
            filename = f"device/{prefix}-{name.rsplit('.',1)[-1]}-query-{len(cycle['waves'])-1}.json"
            content = take(filename)
            observation = query_evidence(json.loads(content), cycle, files)
            observation.update(query=filename, sha256=sha256(content).hexdigest())
            result.setdefault(name, []).append(observation)
    for observations in result.values():
        require(len(observations) == 2 and len({r['program'] for r in observations}) == 2
                and len({r['generation'] for r in observations}) == 2, 'MISSING_PROGRAM')
        first, second = observations
        require(first['recipe'] == second['recipe'] and first['service'] == second['service']
                and [[x[k] for k in ('rank','tp','ep','boot','installed')] for x in first['workers']]
                == [[x[k] for k in ('rank','tp','ep','boot','installed')] for x in second['workers']],
                'PAIR_DRIFT')
    return result


def reviewed_pair(source, row, model, report, report_sha, cycle, item):
    """Accept annotations for precisely one historical pair, never by row alone."""
    expected = dict(source=source, row=row, model=model, report_sha256=report_sha,
                    archive=cycle['archive'], wheel=cycle['artifact'], public=cycle['public'])
    require(all(item.get(k) == v for k, v in expected.items())
            and item.get('automatic_grant') is False, 'REVIEW_IDENTITY')
    require(item.get('grade') in ('原机理一致','部分机理一致','效果代理','证据不足')
            and all(isinstance(item.get(k), str) and item[k].strip() for k in
                    ('scope','basis','invariants','counterexample','version','reader')),
            'REVIEW_BASIS')
    records = [r for r in report['cycles'] if r['public'] == cycle['public']]
    observations = item['queries']
    require(len(records) == len(observations) == 2
            and {r['program'] for r in records} == {'dcat','dcatpfi-registry'}
            and item['pair_sha256'] == fingerprint([records, observations]), 'REVIEW_PAIR')
    for raw, seen in zip(records, observations):
        recipe = seen['recipe']
        require(raw['program'] == seen['program'] and raw['generation'] == seen['generation']
                and seen['variant'] == recipe['name'] == raw['variant'] == cycle['internal']
                and recipe['semantic_version'] == item['version'] and recipe['row'] == row
                and recipe['consumer'] == item['reader'] and seen['service'] == observations[0]['service']
                and recipe == observations[0]['recipe'], 'REVIEW_RECIPE')
        workers = seen['workers']
        routes = report.get('protocol') == 'q4-ep-routes'
        require(len({x['rank'] for x in workers}) == len(workers) == len(raw['calls']) > 0
                and [x['calls'] for x in workers] == raw['calls']
                and all(x['reader'] == item['reader'] and x['reads'] >= x['calls'] >= 0
                        and x['reads'] > 0 and (routes or x['calls']) for x in workers),
                'REVIEW_WORKERS')
        if routes:
            route_cycle(raw)
            require(raw['semantic_version'] == item['version']
                    and [x['reads'] for x in workers] == raw['readers']
                    and [x['owned'] for x in workers] == raw['owned_pairs']
                    and sum(x['remote_to_idle'] for x in workers) == raw['remote_to_idle']
                    and all(x['domain'] == raw['domain_sha256'] and x['installed'] == report['implementation']
                            and len(set(x['steps'])) == len(x['steps']) == x['calls'] for x in workers),
                    'REVIEW_ROUTES')
        elif 'sum' in raw:
            require(report['native_proven'] is report['network_int8_proven'] is False
                    and raw['sum']['dispatch']['consumer'] == item['reader']
                    and [x['reads'] for x in workers] == raw['readers'], 'REVIEW_TP')
        else:
            require([x['reads'] for x in workers] == raw['images'], 'REVIEW_VISION')
    return item
