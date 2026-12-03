"""Plan RF runs from checked acceptance bundles; never grant qualification.

Partition by exact deployment identity before calling the common planner.
An old-release run cannot represent an item whose acceptance is already on RF.
"""
import argparse
import json
from pathlib import Path

from dcatpfi_tools.equivalence import environment_key, plan_final
from dcatpfi_tools.records import hexsha, load, sha_file, verify_evidence


def partition(entries, final_implementation):
    if not hexsha(final_implementation):
        raise ValueError('FINAL_RELEASE_IDENTITY_REQUIRED')
    partitions = {}
    seen = set()
    for entry in entries:
        if entry.get('status') != 'PASSED':
            raise ValueError('ONLY_REVIEWED_ACCEPTANCE_ENTRIES_ALLOWED')
        name = entry['mechanism']
        if name in seen:
            raise ValueError('DUPLICATE_ACCEPTANCE_MECHANISM')
        seen.add(name)
        env = entry['environment']
        environment_key(env)
        deployment = env.get('deployment_sha256')
        if not hexsha(deployment):
            raise ValueError('EXACT_DEPLOYMENT_SHA_REQUIRED')
        if env.get('implementation_sha256') != entry.get('implementation_sha256'):
            raise ValueError('ACCEPTANCE_ENVIRONMENT_IMPLEMENTATION_MISMATCH')
        key = (deployment, entry['implementation_sha256'] == final_implementation)
        partitions.setdefault(key, []).append(entry)
    runs, groups = [], []
    for (deployment, on_rf), members in sorted(partitions.items()):
        part = plan_final(members, final_implementation)
        for run in part['runs']:
            runs.append(dict(run, deployment_sha256=deployment))
        for group in part['groups']:
            groups.append(dict(group, deployment_sha256=deployment,
                               acceptance_on_rf=on_rf,
                               reuse_representative=on_rf))
    runs.sort(key=lambda r: (r['environment']['profile'], r['mechanism']))
    persistent = [r for r in runs if r['mechanism'].startswith(
        ('external.row2_', 'external.row14_'))]
    transient = sorted((r for r in runs if r['class_id'].split('.')[0] not in ('W', 'K', 'C')),
                       key=lambda r: (not r['mechanism'].startswith('18.'), r['mechanism']))
    pilot = persistent[:1] + transient[:1]
    return dict(schema='dcat.rf.exact_deployment_plan.v1',
        final_implementation_sha256=final_implementation,
        acceptance_items=len(entries), runs=runs, groups=groups, pilot=pilot,
        pilot_ready=len(pilot) == 2,
        pilot_gate='EXACT_FINGERPRINTS_BEFORE_REMAINDER; MISMATCH_DIAGNOSE_LOG_FIX',
        qualification_granted=False)


def build(items, final_implementation):
    entries = []
    for item in items:
        directory = Path(item['acceptance_bundle'])
        record_path = directory / 'acceptance-record.json'
        record = load(record_path)
        verify_evidence(record, directory, _acceptance_only=True)
        env_path = Path(item['environment'])
        env = load(env_path)
        for key in ('implementation_sha256', 'deployment_sha256'):
            if env.get(key) != record.get(key):
                raise ValueError('ACCEPTANCE_ENVIRONMENT_MISMATCH:' + key)
        entries.append(dict(status='PASSED', mechanism=record['mechanism'],
            class_id=record['class_id'], implementation_sha256=record['implementation_sha256'],
            environment=env, review=dict(path=str(record_path), sha256=sha_file(record_path)),
            environment_original=dict(path=str(env_path), sha256=sha_file(env_path))))
    result = partition(entries, final_implementation)
    result['acceptance_sources'] = entries
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--final-implementation', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = build(load(args.inputs)['items'], args.final_implementation)
    with Path(args.output).open('x', encoding='utf8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(dict(acceptance_items=result['acceptance_items'],
        runs=len(result['runs']), groups=len(result['groups']),
        pilot=[r['mechanism'] for r in result['pilot']], qualification_granted=False)))
