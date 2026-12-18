"""Replay the actual Worker recipes of paired vision and TP receipts.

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
        require(actual == recipe and actual['name'] == variant and actual['semantic_version']
                and actual['consumer'] == r['reader'] and actual['mode'] == r['mode']
                and actual['gain'] == r['gain'], 'QUERY_RECIPE')
        attempts = r['attempts']
        require(attempts['failed'] == 0 and attempts['hits'] == cycle['hits'][ix] > 0
                and attempts['consumed'] == cycle['calls'][ix] > 0,
                'QUERY_CONSUMPTION')
        tp = identity['tp']
        require(len(tp) == len(set(tp)) and item['rank'] in tp and set(tp) <= set(ranks),
                'QUERY_TP')
        row = dict(rank=item['rank'], tp=tp, ep=identity['ep'], boot=identity['boot'],
                   replica=identity.get('replica'), installed=installed['sha256'],
                   loaded_count=len(installed['loaded']), reader=r['reader'], reads=r['readers'], calls=attempts['consumed'])
        if 'sum' in cycle:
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
    require(sha256(raw).hexdigest() == report['archive'] == proof['local_archive_sha256']
            and proof['device_manifest'] == report['manifest']
            and report['qualification_granted'] is False, 'SOURCE_ARCHIVE')
    result = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
        members = {m.name: m for m in archive}
        require(len(members) == len(archive.getmembers()), 'ARCHIVE_DUPLICATE')

        def take(key):
            require(members[key].isfile(), 'NOT_A_FILE')
            return archive.extractfile(members[key]).read()

        build = json.loads(take('in/build.json'))
        wheel = take('in/' + build['wheel'])
        require(sha256(wheel).hexdigest() == report['wheel'] == build['sha256']
                and sha256(take('in/inputs.json')).hexdigest() == report['inputs'], 'SOURCE_BUILD')
        with zipfile.ZipFile(io.BytesIO(wheel)) as package:
            names = package.namelist()
            require(len(names) == len(set(names)), 'WHEEL_DUPLICATE')
            files = {k: sha256(package.read(k)).hexdigest() for k in names}
        for cycle in report['cycles']:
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
        require(len({x['rank'] for x in workers}) == len(workers) == len(raw['calls']) > 0
                and [x['calls'] for x in workers] == raw['calls']
                and all(x['reader'] == item['reader'] and x['reads'] >= x['calls'] > 0 for x in workers),
                'REVIEW_WORKERS')
        if 'sum' in raw:
            require(report['native_proven'] is report['network_int8_proven'] is False
                    and raw['sum']['dispatch']['consumer'] == item['reader']
                    and [x['reads'] for x in workers] == raw['readers'], 'REVIEW_TP')
        else:
            require([x['reads'] for x in workers] == raw['images'], 'REVIEW_VISION')
    return item
