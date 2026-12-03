"""Audit read-only originals against the frozen technical review, not qualification."""
import argparse
import hashlib
import json
from pathlib import Path


def review(rows, document):
    names = [record['l3']['mechanism'] for record in document['records']]
    if len(set(names)) != len(names):
        raise ValueError('REFERENCE_DUPLICATE_MECHANISM')
    if len(rows) != 2 or sorted(row.get('rank', -1) for row in rows) != [0, 1]:
        raise ValueError('READONLY_TWO_RANKS_REQUIRED')
    items = []
    for row in sorted(rows, key=lambda value: value['rank']):
        if any(row.get(key) is not False for key in
               ('authority_installed', 'permits_installed', 'injection_performed', 'model_tensors_read')):
            raise ValueError('READONLY_CONTRACT_MISSING')
        by_name = {item['mechanism']: item for item in row['items']}
        if len(by_name) != len(row['items']) or set(by_name) != set(names):
            raise ValueError('READONLY_EXACT_MECHANISM_COVERAGE_REQUIRED')
        for name in names:
            item = by_name[name]
            spec = document['technical_review'][name]
            observed = item['technical']['observations']
            reasons = list(item['reasons'])
            # An applicable verdict must contain every actual callable proof.
            # Failed target inspection may omit observations, but must not pass.
            if item['status'] == 'DIRECTLY_APPLICABLE':
                if reasons or item['technical'].get('applicable') is not True:
                    raise ValueError('READONLY_FALSE_APPLICABILITY:' + name)
                expected = {(t['root'], t['module_path'], t['attribute']): t['expected']
                            for t in spec['targets']}
                actual = {(t['target']['root'], t['target']['module_path'], t['target']['attribute']): t
                          for t in observed}
                if len(actual) != len(observed) or set(actual) != set(expected):
                    raise ValueError('READONLY_CALLABLE_PROOF_INCOMPLETE:' + name)
                if any(actual[key]['observed'] != value or actual[key]['differences']
                       for key, value in expected.items()):
                    raise ValueError('READONLY_CALLABLE_PROOF_CHANGED:' + name)
                for role in spec['native_roles']:
                    native = row['native'].get(role, {})
                    if (native.get('status') != 'DIRECTLY_APPLICABLE'
                            or native.get('sha256') != document['native_sha256'][role]
                            or native.get('calls_executed') is not False
                            or not native.get('symbols') or not all(native['symbols'].values())):
                        raise ValueError('READONLY_NATIVE_PROOF_INCOMPLETE:' + name)
            elif not reasons:
                raise ValueError('READONLY_REFUSAL_REASON_MISSING:' + name)
            if item.get('qualification_granted') is not False:
                raise ValueError('READONLY_CANNOT_GRANT_QUALIFICATION')
            items.append(dict(rank=row['rank'], mechanism=name, status=item['status'],
                              reasons=reasons, callable_proofs=len(observed),
                              qualification_granted=False))
    mismatches = []
    for name in names:
        pair = [item for item in items if item['mechanism'] == name]
        if (pair[0]['status'], sorted(pair[0]['reasons'])) != (pair[1]['status'], sorted(pair[1]['reasons'])):
            mismatches.append(name)
    return dict(schema='dcat.readonly.independent-review.v1', items=items,
                rank_decision_mismatches=mismatches,
                all_directly_applicable=all(item['status'] == 'DIRECTLY_APPLICABLE' for item in items),
                qualification_granted=False,
                note='Callable/source/Native evidence only. Reference resolved_targets are not new live census evidence; missing model semantics require adaptation.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(json.loads(args.survey.read_bytes()), json.loads(args.registry.read_bytes()))
    result.update(survey_sha256=hashlib.sha256(args.survey.read_bytes()).hexdigest(),
                  registry_sha256=hashlib.sha256(args.registry.read_bytes()).hexdigest())
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
