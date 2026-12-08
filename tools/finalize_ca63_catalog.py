"""Publish reviewed documentation only after the last ca63 independent review."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'docs/v1.1-20261206/entry-audit-20261207'


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(tool, *args):
    return subprocess.check_output([sys.executable, '-X', 'utf8', str(ROOT/'tools'/tool), *map(str, args)], cwd=ROOT).decode('utf-8')


def main():
    state = load(DOCS/'implementation-state.json')
    assert state['single_candidate_regression']['passed'] == 61
    assert state['current_window']['closed'] and state['current_window']['status'] == 'INDEPENDENTLY_PASSED'
    assert load(DOCS/'a2-65-progress.json')['single_candidate']['passed'] == 61
    catalog = DOCS/'entry-contract-catalog.json'
    backup = ROOT/'.codex-tmp'/('catalog-before-final-ca63-'+sha(catalog)+'.json')
    if not backup.exists():
        shutil.copyfile(catalog, backup)
    print(run('review_ca63_catalog_annotations.py'), flush=True)
    shutil.copyfile(ROOT/'.codex-tmp/entry-contract-catalog-annotated-draft.json', catalog)
    summary = json.loads(run('generate_injection_point_map.py', '--catalog', catalog,
        '--progress', DOCS/'a2-65-progress.json', '--evidence-root', ROOT/'.codex-tmp/r63',
        '--output', DOCS/'injection-point-map.md', '--write-observations',
        '--readonly-root', ROOT/'.codex-tmp/contracts-evidence/ca05-readonly-w05',
        '--readonly-review', ROOT/'.codex-tmp/contracts-evidence/ca05-readonly-review.json'))
    final_sha = sha(catalog)
    snapshot = ROOT/'.codex-tmp'/('entry-contract-catalog-final-'+final_sha+'.json')
    if not snapshot.exists():
        shutil.copyfile(catalog, snapshot)
    source = ROOT/'.codex-tmp/contracts-evidence/ca05-readonly-w05/survey-before.json'
    report = DOCS/'deployment-impact-ca05-final-replay.json'
    print(run('deployment_impact_report.py', source, source, '--left-at', '/ranks/0', '--right-at', '/ranks/0', '--catalog', catalog, '--output', report), flush=True)
    left = ROOT/'.codex-tmp/r63/r1/ca63-regression-r1-w01/installed-identity.json'
    right = ROOT/'.codex-tmp/v030-source-preflight/source-guards.json'
    partial = DOCS/'deployment-impact-026-030-final-replay.json'
    print(run('deployment_impact_report.py', left, right, '--catalog', catalog, '--output', partial), flush=True)
    for output in (report, partial):
        value = load(output)
        assert value['inputs']['catalog']['sha256'] == final_sha
        assert value['admission_decision'] is None and value['compatibility_decision'] is None and value['recovery_decision'] is None
    tests = load(DOCS/'injection-point-map-tool-tests.json')
    tests.update(draft_generation='FINAL_STAGE4_61_REVIEWED', final_generation=summary,
        catalog_sha256=final_sha, map_sha256=sha(DOCS/'injection-point-map.md'))
    save(DOCS/'injection-point-map-tool-tests.json', tests)
    tests = load(DOCS/'deployment-impact-tool-tests.json')
    tests['final_catalog_replays'] = dict(catalog_sha256=final_sha,
        self_replay=dict(file=report.name, sha256=sha(report), inputs=load(report)['inputs']),
        partial_026_030=dict(file=partial.name, sha256=sha(partial), inputs=load(partial)['inputs']),
        scope='ARCHIVED_FACTS_TOOL_VALIDATION_NOT_CA65_PREDICTION_OR_LIVE_030_PROOF')
    save(DOCS/'deployment-impact-tool-tests.json', tests)
    print(json.dumps(dict(status='DOCUMENTATION_COMPLETE', **summary, catalog_sha256=final_sha)), flush=True)


if __name__ == '__main__':
    main()
