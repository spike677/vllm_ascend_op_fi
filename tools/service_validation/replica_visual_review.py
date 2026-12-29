"""Read-only comparison of two-API visual targets from an immutable service archive."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

from dcatpfi_tools.service_replica_target import visual_target
from dcatpfi_tools.service_replicas import merge_views
from fault_injection.b3.service_catalogue import PATCH_NAMES


def compare(archive, expected):
    with archive.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError('ARCHIVE_CHANGED')
        stream.seek(0)
        snapshots = {'startup': [], 'final': []}
        sources = {}
        with tarfile.open(mode='r|gz', fileobj=stream) as tar:
            for member in tar:
                hit = re.fullmatch(r'device/([a-f0-9]{32})-api-([01])/discovery-(startup|final)\.json',
                                   member.name)
                if not hit and member.name != 'in/build.json':
                    continue
                if member.name in sources or not member.isfile() or member.size > (32 << 20):
                    raise ValueError('UNEXPECTED_ARCHIVE_MEMBER')
                raw = tar.extractfile(member).read()
                sources[member.name] = hashlib.sha256(raw).hexdigest()
                record = json.loads(raw)
                if hit:
                    run, api, phase = hit.groups()
                    if (record['frontend']['run'],record['frontend']['api_index']) != (run,int(api)):
                        raise ValueError('ARCHIVE_SCOPE')
                    snapshots[phase].append(record)
                else:
                    build = record
    if len(sources) != 5 or any(len(v) != 2 for v in snapshots.values()):
        raise ValueError('INCOMPLETE_ARCHIVE')
    start = merge_views(snapshots['startup'])
    stop = merge_views(snapshots['final'], startup=snapshots['startup'])
    if stop['phase'] != 'before_stop':
        raise ValueError('NO_CLOSING_SNAPSHOT')
    table = {}
    content = snapshots['startup'][0]['identity'][0]['software']['sha256']
    for phase, records in snapshots.items():
        ids = {x['rank']:x for x in records[0]['identity']}
        for name in PATCH_NAMES:
            rows = {w['rank']:w['sites'][name] for w in records[0]['sites']}
            if any(not r.get('candidate_only') or 'permit' in r for r in rows.values()):
                raise ValueError('NOT_READ_ONLY_CANDIDATES')
            target = visual_target(start, ids, rows, name, software=content)
            target.validate(start)
            entry = table.setdefault(name, dict(site=target.site, model=target.model))
            entry[phase] = target.digest
            entry['witnesses_'+phase] = {r:s['witness'] for r,s in rows.items()}
    if any(r['startup'] != r['final'] for r in table.values()):
        raise ValueError('VISUAL_TARGET_CHANGED')
    if len({r['startup'] for r in table.values()}) != len(table):
        raise ValueError('VARIANT_COLLISION')
    return dict(archive=expected, files=sources, wheel_observed=build['sha256'],
                software_observed=content, launch=start['operation'], tp=start['tp'], ep=start['ep'],
                roles=table, control_enabled=False, qualification_granted=False,
                installation_of_reviewer_is_runtime=False, injected=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('expected')
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    result = compare(args.archive, args.expected)
    with args.report.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write('\n')
