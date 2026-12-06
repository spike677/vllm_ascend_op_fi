"""Check task-table indexes and source associations, not remote raw bytes."""
import collections
import datetime
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from fault_injection.b3.catalogue import LIBRARY
from fault_injection.b3.generic_catalogue import MODES
from dcatpfi_tools.b3_public_names import INTERNAL_TO_PUBLIC
from update_tasks import ALLOWED


def verify():
    state = json.loads((HERE / 'pilot-state.json').read_bytes())
    tasks = state['tasks']
    assert len(tasks) == len({t['id'] for t in tasks}) == len({t['name'] for t in tasks}) == 76
    assert {t['name'] for t in tasks if t['kind'] == 'library'} == set(LIBRARY)
    assert {t['name'] for t in tasks if t['kind'] == 'generic'} == {
        f'generic.{target}.{mode}' for target, modes in MODES.items() for mode in modes}
    assert sum(t['kind'] == 'framework' for t in tasks) == 9
    variants = json.loads((HERE / 'variants.json').read_bytes())['rows']
    mapping = collections.defaultdict(set)
    for row in variants:
        mapping[row['b3_name']].add(row['mechanism'])
    checked_reviews = 0
    for task in tasks:
        assert task['status'] in ALLOWED, task['id']
        assert type(task['screenshot_ready']) is bool, task['id']
        if task['kind'] == 'library':
            assert set(task['old_names']) == mapping[task['name']], task['id']
        if task.get('evidence_hold'):
            assert task['status'] not in ('代表项实测通过', '本组已铺开', '验收登记通过'), task['id']
        if task['screenshot_ready']:
            assert task['status'] in ('本组已铺开', '验收登记通过'), task['id']
        matches = []
        latest = task.get('latest_candidate_review')
        if task['kind'] != 'framework' and task['status'] == '代表项实测通过':
            assert latest, (task['id'], 'PASSED_ITEM_SOURCE_INDEX_REQUIRED')
        for evidence in task['evidence']:
            path = HERE / evidence
            assert path.is_file(), (task['id'], evidence)
            if latest and path.name.startswith('a2-w') and path.suffix == '.json':
                doc = json.loads(path.read_bytes())
                matches += [(row, doc) for row in doc.get('items', []) if row['path'] == latest['path']]
        if latest:
            assert len(matches) == 1, (task['id'], 'REVIEW_INDEX_AMBIGUOUS')
            row, doc = matches[0]
            approved_public=INTERNAL_TO_PUBLIC[task['name']]
            assert task.get('public_name',approved_public)==approved_public, task['id']
            assert row['name'] in {task['name'].replace('.', '_'),approved_public.replace('.', '_')}, task['id']
            assert row['sha256'] == latest['sha256'], task['id']
            assert row['review']['status'] == latest['status'], task['id']
            assert doc['window-state.json']['source_manifest_sha256'] == latest['source_manifest_sha256'], task['id']
            if task['status'] == '代表项实测通过':
                assert latest['status'] == 'PASSED', task['id']
            checked_reviews += 1
    return dict(status='TASK_INDEX_CONSISTENT', checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                tasks=len(tasks), kinds=dict(collections.Counter(t['kind'] for t in tasks)),
                statuses=dict(collections.Counter(t['status'] for t in tasks)), reviewed_indexes=checked_reviews,
                screenshot_ready=sum(t['screenshot_ready'] for t in tasks),
                raw_remote_bytes_reverified=False, qualification_granted=False)


if __name__ == '__main__':
    result = verify()
    (HERE / 'task-index-review.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(result, ensure_ascii=False))
