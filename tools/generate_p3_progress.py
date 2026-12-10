"""Current candidate progress, separate from historical qualification records."""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/v1.1-20261206/entry-audit-20261207'


def read(path):
    return json.loads(path.read_bytes())


def reference(path):
    return dict(path=path.relative_to(ROOT).as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    candidate_path = DOC / 'p3-r6b-candidate-20261210.json'
    candidate = read(candidate_path)
    manifest = candidate['source_manifest_sha256']
    state = read(DOC / 'p3-live-state-20261210.json')
    windows = []
    for name, item in sorted(state['windows'].items(), key=lambda x: int(x[0][1:])):
        s = item['state']
        if s['source_manifest_sha256'] != manifest:
            continue
        record = dict(window=name, **{k: s.get(k) for k in
                      ('profile', 'status', 'phase', 'item', 'window_closed',
                       'isolation_removed', 'elapsed_seconds', 'first_error')})
        record['role_only'] = bool(s.get('role_only'))
        if record['role_only'] and s['window_closed']:
            record['raw_controller_phase'] = record['phase']
            record['phase'] = ('ROLE_WINDOW_COMPLETE' if s['status'] == 'PASSED'
                               else 'ROLE_WINDOW_STOPPED')
        if not record['role_only']:
            record['daily_controller_completed'] = s.get('completed', [])
            record['daily_controller_failed'] = s.get('failed_items', [])
        review_path = DOC / ('p3-' + name + '-role-review-20261210.json')
        daily_review_path = DOC / ('p3-' + name + '-independent-review-20261210.json')
        if daily_review_path.exists():
            review_path = daily_review_path
        if review_path.exists():
            review = read(review_path)
            assert review['source_manifest_sha256'] == manifest
            rows = review['roles']['results']
            record.update(role_counts=dict(collections.Counter(r['status'] for r in rows)),
                          passed_positions=sum(r.get('positions', 0) for r in rows
                                               if r['status'] == 'PASSED'),
                          independent_review=reference(review_path))
            if 'daily' in review:
                record['daily_independently_reviewed'] = {
                    n: row['status'] for n, row in review['daily']['results'].items()}
        windows.append(record)
    result = dict(candidate=candidate['candidate'], source_manifest_sha256=manifest,
                  candidate_evidence=reference(candidate_path), windows=windows,
                  qualification_granted=False,
                  historical_r3_results='Retained separately; not counted for this candidate.',
                  pending=['Complete both-image role review including explicit refusals',
                           'Both-image R1 21 daily cycles with validation4 under this candidate',
                           'Observer OFF/ON/OFF', 'Framework-fact binding and actual new-model adaptation'])
    target = DOC / 'p3-current-progress-20261210.json'
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    index_path = DOC / 'current-evidence-index.json'
    index = read(index_path)
    for p in (candidate_path, target):
        index['sources'][p.name] = reference(p)['sha256']
    index['p3_active_candidate'] = candidate_path.name
    index['p3_execution_progress'] = target.name
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
