"""Create a separate empty ca64 ledger after all ca63 reviews; never migrate PASS."""
import copy
import datetime
import json
from pathlib import Path
from tools.collect_ca64_regression_window import DOCS, CANDIDATE, SHA, read, sha, write

CA63 = '5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c'


def fresh_progress(old, names, now):
    assert len(names) == 61 and len(set(names)) == 61, 'EXACT_61_SCOPE_REQUIRED'
    assert old['single_candidate'] == dict(candidate='ca63', source_manifest_sha256=CA63, passed=61, total=61)
    rows = {r['public_name']: r for r in old['rows']}
    assert len(rows) == len(old['rows']) == 65
    for name in names:
        row = rows[name]
        assert row['single_candidate_status'] == 'INDEPENDENTLY_PASSED'
        assert row['single_candidate'] == 'ca63' and row['source_manifest_sha256'] == CA63
        assert row['result']['status'] == 'PASSED' and row['evidence'] and row['raw_manifest_sha256']
    result = copy.deepcopy(old)
    result.update(updated_at=now, current_window=None, current_open_names=0,
                  last_completed_deployment_open_names=0, cumulative_fault_recovery=0,
                  historical_cumulative_fault_recovery=61,
                  single_candidate=dict(candidate='ca64', source_manifest_sha256=SHA, passed=0, total=61))
    for row in result['rows']:
        row['ca63_review'] = copy.deepcopy(rows[row['public_name']])
        row['qualification_granted'] = False
        if row['public_name'] in names:
            row.update(status='CA64_REGRESSION_PENDING', single_candidate_status='PENDING',
                single_candidate='ca64', source_manifest_sha256=SHA, evidence=None, result=None,
                raw_window=None, raw_manifest_sha256=None)
    return result


def main():
    state = read(DOCS/'implementation-state.json')
    assert state['single_candidate_regression']['passed'] == 61, 'CA63_STAGE4_NOT_COMPLETE'
    assert state['current_window']['closed'] and state['current_window']['status'] == 'INDEPENDENTLY_PASSED'
    assert 'ca64_regression' not in state, 'CA64_LEDGER_ALREADY_INITIALIZED'
    assert state['ca64_candidate']['source_manifest_sha256'] == sha(CANDIDATE/'source-manifest.json') == SHA
    for rel, digest in read(CANDIDATE/'source-manifest.json').items():
        assert sha(CANDIDATE/'extracted/source'/rel) == digest, rel
    no_device = read(DOCS/'ca64-no-device.json')
    assert no_device['status'] == 'PASSED' and no_device['tests'] == 668 and no_device['skipped'] == 0
    scope = read(DOCS/'ca63-regression-scope-check.json')
    names = [n for group in scope['groups'].values() for n in group]
    old = read(DOCS/'a2-65-progress.json')
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    progress = fresh_progress(old, names, now)
    outputs = ('a2-ca64-progress.json', 'ca64-regression-scope-check.json', 'a2-ca64-current-summary.md')
    assert not any((DOCS/f).exists() for f in outputs), 'CA64_OUTPUT_ALREADY_EXISTS'
    scope.pop('source_files_unchanged', None)
    scope.update(source_manifest_sha256=SHA, source_files_verified=466, candidate='ca64')
    write(DOCS/outputs[0], progress)
    write(DOCS/outputs[1], scope)
    (DOCS/outputs[2]).write_text('# ca64 单一候选回归\n\n'
        '历史各候选累计 61/65；ca63 单一候选 61/61 的原件保留。'
        'ca64 从 0/61 开始，全部使用新进程、新绑定和新原件，不迁移通过项、不授予 L3。'
        '候选源码清单：`'+SHA+'`。\n', encoding='utf-8')
    state['ca64_regression'] = dict(candidate='ca64', source_manifest_sha256=SHA,
        passed=0, total=61, status='READY_FOR_R1', windows=[], historical_passed=61, historical_total=65)
    state.update(updated_at=now, status='CA64_SINGLE_CANDIDATE_READY_FOR_R1')
    write(DOCS/'implementation-state.json', state)
    print(json.dumps(dict(candidate='ca64', passed=0, total=61, migrated_results=0)))


if __name__ == '__main__':
    main()
