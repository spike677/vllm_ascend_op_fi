"""Offline, conservative contract impact report. Never migrate qualification."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'docs/v1.1-20261206/entry-audit-20261207'
ADDED_FILES = {
    'runner_adapters.py': ('C09', 'C22', 'C36', 'C37', 'C38'),
    'runner_control.py': ('C09', 'C22', 'C36', 'C37', 'C38'),
    'runner_source_contracts.py': ('C37',),
    'reviewed_runner_contracts.py': ('C37',),
    'component_interfaces.py': (), 'component_profile.py': (),
    # Reviewed transitive helpers absent from the catalog's direct entry list.
    # They all affect a shared foundation, therefore expand to all dependants.
    'contract_observer.py': ('C36',),
    'foundation_binding.py': ('C23', 'C36', 'C37', 'C38'),
    'foundation_protocol.py': ('C23', 'C36', 'C37', 'C38'),
}


def impact(files=(), components=(), *, splits=None, evidence=None, guards=None):
    splits = splits if splits is not None else json.loads((DOCS/'a2-component-model-20261209/contract-split-38.json').read_bytes())
    evidence = evidence if evidence is not None else json.loads((DOCS/'current-evidence-index.json').read_bytes())
    guard_path=DOCS/'runtime-guard-inventory-20261209.json'
    guards=guards if guards is not None else (json.loads(guard_path.read_bytes())['guards'] if guard_path.exists() else [])
    guard_changes=[]; guard_names=set()
    by_file = {}
    by_component = {}
    for row in splits:
        cid = row['id']
        by_component.setdefault(row['component'], set()).add(cid)
        for ref in row['current_implementation']['source_refs'].values():
            if ref.get('repo') == 'product':
                by_file.setdefault(ref['path'], set()).add(cid)
    for name, cids in ADDED_FILES.items():
        by_file['fault_injection/b3/'+name] = set(cids)
    affected = set(); unmapped = []; changes = []
    for kind, values, table in [('file', files, by_file), ('component', components, by_component)]:
        for value in values:
            value = value.replace('\\', '/')
            matches=[g for g in guards if kind=='file' and g['path']==value]
            guard_changes.extend(matches)
            guard_names.update(n for g in matches for n in g['dependent_public_names'])
            if value not in table:
                if not matches:unmapped.append(dict(kind=kind, value=value))
                else:changes.append(dict(kind=kind,value=value,contracts=[],guard_ids=[g['id'] for g in matches]))
            else:
                affected.update(table[value])
                changes.append(dict(kind=kind, value=value, contracts=sorted(table[value])))
    # Unmapped product code is not interpreted as harmless.
    names = sorted({n for row in splits if row['id'] in affected for n in row['dependent_public_names']} | guard_names)
    records = []
    for row in evidence['names']:
        hit = row['public_name'] in names or bool(unmapped)
        records.append(dict(public_name=row['public_name'], previous_evidence=row['evidence'],
            previous_evidence_status='HISTORICAL_ONLY' if hit else 'UNAFFECTED_SCOPE_REVIEW_REQUIRED',
            must_retest=hit, qualification_transferred=False))
    historically_runnable = sorted({r['public_name'] for r in evidence['names']
                                   if (r.get('evidence') or '').startswith('ca63-regression-') or r.get('evidence') == 'ca63-native-tail-independent-review.json'})
    return dict(schema='dcat.component-change-impact.v1', changes=changes,
        contracts=sorted(affected), affected_names=names, unmapped=unmapped, legacy_and_device_guards=guard_changes,
        decision='REVIEW_REQUIRED' if unmapped else 'MAPPED', evidence=records,
        retest_names=sorted(r['public_name'] for r in records if r['must_retest']),
        historically_runnable_names=[n for n in historically_runnable if n in names or unmapped],
        qualification_transferred=False, hardware_run_authorized=False,
        rule='Shared control changes invalidate current applicability evidence for every dependent name; historical originals remain valid history.')


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--file', action='append', default=[]);p.add_argument('--component', action='append', default=[]);p.add_argument('--output', required=True, type=Path)
    a=p.parse_args();result=impact(a.file, a.component)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(contracts=len(result['contracts']), names=len(result['retest_names']), unmapped=result['unmapped'])))
