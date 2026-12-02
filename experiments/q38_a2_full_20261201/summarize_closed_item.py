"""Derived review index; never grants final registration or edits originals."""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_bytes())


def reference(path):
    path = Path(path)
    return dict(path=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def summarize(directory, review_path, mechanism, release_source, release_tag):
    directory = Path(directory)
    mapping = load(directory / 'sources.json')['files']
    reviews = load(review_path)
    if len(reviews)!=1:raise ValueError('SINGLE_ITEM_REVIEW_REQUIRED')
    review=reviews[0]
    ref = mapping[review['original']['remote_name']]
    path = directory / ref['local']
    if reference(path)['sha256'] != ref['sha256']:
        raise ValueError('ITEM_ORIGINAL_SHA_MISMATCH')
    if review['original']['sha256']!=ref['sha256']:raise ValueError('ITEM_REVIEW_ORIGINAL_MISMATCH')
    if review['status'] != 'PASSED' or review['issues']:
        raise ValueError('ITEM_REVIEW_NOT_PASSED')
    raw = load(path)
    if raw.get('identity',{}).get('mechanism')!=mechanism:raise ValueError('ITEM_MECHANISM_MISMATCH')
    report_path = directory / 'window-report-snapshot.json'
    report = load(report_path)
    matches = [i for i in report['mechanisms'] if i['mechanism'] == mechanism]
    if len(matches) != 1 or matches[0]['status'] not in ('ITEM_CLOSED', 'PASSED'):
        raise ValueError('ITEM_NOT_CLOSED_IN_REPORT')
    item = matches[0]
    audits = item['negative_audit']
    if (item['missing_permit']['exit_code'] != 4 or sorted(r['rank'] for r in audits) != [0, 1]
            or any(r.get(k) != 0 for r in audits for k in ('leases', 'owners', 'bindings', 'wrappers'))):
        raise ValueError('ITEM_NEGATIVE_NOT_PROVEN')
    scopes = raw['scopes'] + [raw['reopen_scope']]
    if len(scopes) != 3 or [s['owner'] for s in scopes] != review['owners']:
        raise ValueError('ITEM_THREE_CYCLE_OWNER_MISMATCH')
    if any(s['worker_identity'] != scopes[0]['worker_identity'] for s in scopes):
        raise ValueError('ITEM_WORKERS_CHANGED')
    return dict(status='THREE_CYCLES_REVIEWED', mechanism=mechanism,
        release_source=release_source, release_tag=release_tag,
        source_manifest_sha256=review['source_manifest_sha256'],
        implementation_sha256=raw['implementation_sha256'], review=reference(review_path),
        negative_report=reference(report_path), negative=dict(exit_code=4, all_rank_zero=True),
        cycles=[dict(cycle=i, owner=s['owner'], ranks=s['evidence']['ranks']) for i, s in enumerate(scopes)],
        worker_identity=scopes[0]['worker_identity'],
        wall_seconds=item['wall_seconds'], closing=raw['service_closing'],
        original_index=reference(directory / 'sources.json'), formal_qualification=False,
        pending=['final_release_equivalence_or_cross_process', 'L3', 'P5'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('directory', 'review', 'mechanism', 'release-source', 'release-tag', 'output'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    result = summarize(a.directory, a.review, a.mechanism, a.release_source, a.release_tag)
    with Path(a.output).open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2); f.write('\n')
    print(json.dumps(dict(mechanism=result['mechanism'], status=result['status'],
        wall_seconds=result['wall_seconds'], formal_qualification=False)))
