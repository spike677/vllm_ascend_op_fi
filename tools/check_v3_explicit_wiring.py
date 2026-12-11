"""Check explicit source-review protocols survive final registry generation."""
import hashlib
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'


def check(worktree):
    source = Path(worktree) / 'fault_injection/b3/component_rules.py'
    registry = runpy.run_path(str(source))['REGISTRY']
    images = {v['profile']: v for v in registry['images'].values()}
    contracts = {v['id']: v for v in json.loads((DOC / 'boundary-contracts-v3.json').read_bytes())['contracts']}
    checked = []
    for path in sorted(DOC.glob('*-semantic-review-v3.json')):
        for packet in json.loads(path.read_bytes()).get('results', []):
            review = packet['review']
            requirement = review.get('runtime_requirement')
            if not requirement:
                continue
            contract = contracts[packet['internal_name']]
            model = review['implementation'].replace(':', '.')
            proof = images[packet['image']]['model_role_wiring'][model][contract['role']]
            proof = proof.get('variant_wiring', {}).get(contract['id'], proof)
            assert proof['runtime_requirements'] == [requirement], (path.name, packet['image'], contract['id'], proof['runtime_requirements'], requirement)
            assert contract['id'] in proof['reviewed_internal_names']
            checked.append(dict(image=packet['image'], model=model, name=contract['id'], requirement=requirement))
    assert checked, 'NO_EXPLICIT_PROTOCOLS_CHECKED'
    return dict(status='PASSED', registry_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), count=len(checked), checks=checked, qualification_granted=False)


if __name__ == '__main__':
    result = check(sys.argv[1])
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'checks'}))
