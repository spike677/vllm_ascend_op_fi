"""Mirror a raw executor checkpoint; never convert execution into review PASS."""
import datetime
import json
import pathlib
import sys

raw = json.loads(pathlib.Path(sys.argv[1]).read_bytes().decode('utf-8-sig'))
assert raw['source_manifest_sha256'] == '5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c'
docs = pathlib.Path(__file__).resolve().parents[1] / 'docs/v1.1-20261206/entry-audit-20261207'
path = docs / 'implementation-state.json'
state = json.loads(path.read_bytes())
if state.get('schema') == 'dcat.generated-current-state.v1':
    raise SystemExit('GENERATED_STATE_READ_ONLY: retain raw checkpoint; update evidence index and run generate_current_evidence_state.py')
window = raw['container'].removeprefix('dcat-contract-')
closed = raw.get('window_closed', False)
active = dict(window=window, status=raw['status'], closed=closed, phase=raw.get('phase'),
              item=raw.get('item'), fault_active=raw['fault_active'],
              bound_contracts=raw.get('bound_contracts', 0), open_names=raw.get('open_names', 0),
              window_completed_names=raw['completed'], failed_items=raw.get('failed_items', []),
              independent_review_pending=True, source_manifest_sha256=raw['source_manifest_sha256'],
              seconds=raw['elapsed_seconds'], deadline_seconds=7200, isolation_policy='NEVER_STOP_OTHERS')
if state.get('current_window') and state['current_window']['window'] == window:
    state['current_window'].update(active)
else:
    state['current_window'] = active
state['reporting_counts'].update(current_deployment=None if closed else window,
                                 current_deployment_open_names=0 if closed else raw.get('open_names', 0),
                                 current_deployment_bound_contracts=0 if closed else raw.get('bound_contracts', 0))
state['single_candidate_regression'].update(current_window_completed_count=len(raw['completed']),
                                            status=raw['regression_group'] + '_' + raw['status'])
state['status'] = 'CA63_SINGLE_CANDIDATE_REGRESSION_' + raw['regression_group'] + '_' + raw['status']
state['phases_are_historical'] = True
state['updated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
path = docs / 'a2-65-progress.json'
progress = json.loads(path.read_bytes())
progress.update(current_window=None if closed else window,
                current_open_names=0 if closed else raw.get('open_names', 0), updated_at=state['updated_at'])
path.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(dict(window=window, phase=raw.get('phase'), item=raw.get('item'),
                     completed=len(raw['completed']), failed=raw.get('failed_items', []),
                     closed=closed, status=raw['status'], error=raw.get('error'),
                     single_candidate_reviewed=state['single_candidate_regression']['passed'],
                     current_open=0 if closed else raw.get('open_names', 0)), ensure_ascii=False))
