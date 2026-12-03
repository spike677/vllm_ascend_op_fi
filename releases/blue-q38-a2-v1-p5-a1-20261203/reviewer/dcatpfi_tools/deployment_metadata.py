"""Deployment evidence metadata; never grants runtime admission."""
from pathlib import Path


def effect_absent(record):
    return record.get('effect_status') == 'E0' or record.get('applicability') == 'EFFECT_NOT_ESTABLISHED'


def deployment_view(record):
    if record is None:
        return dict(applicability='NO_CURRENT_L3_RECORD', applicability_label='当前部署无记录',
                    resolved_targets=[], resolved_target_count=0)
    app = 'EFFECT_NOT_ESTABLISHED' if effect_absent(record) else record.get('applicability', 'PENDING_REVIEW')
    labels = {'AVAILABLE': '可用', 'ACCEPTANCE_REQUIRED': '待验收',
              'EFFECT_NOT_ESTABLISHED': '效果不成立', 'NOT_APPLICABLE': '当前部署不适用'}
    targets = record.get('resolved_targets', [])
    return dict(applicability=app, applicability_label=labels.get(app, '待审查'),
                resolved_targets=targets, resolved_target_count=len(targets),
                census=record.get('census'))


def verify_census(record, base):
    from .records import Refusal, hexsha, sha_file, load
    ev = record.get('census')
    if not isinstance(ev, dict) or not hexsha(ev.get('sha256')) or not ev.get('path'):
        raise Refusal('FORMAL_EVIDENCE_MISSING:census')
    path = Path(ev['path'])
    path = path if path.is_absolute() else Path(base) / path
    if not path.is_file() or sha_file(path) != ev['sha256']:
        raise Refusal('EVIDENCE_SHA_MISMATCH:census')
    census = load(path)
    for field in ('implementation_sha256', 'deployment_sha256'):
        if census.get(field) != record.get(field):
            raise Refusal('CENSUS_IDENTITY_MISMATCH:' + field)
    entries = [x for x in census.get('mechanisms', []) if x.get('mechanism') == record['mechanism']]
    if len(entries) != 1:
        raise Refusal('CENSUS_MECHANISM_MISSING_OR_DUPLICATE')
    entry = entries[0]
    targets = entry.get('resolved_targets')
    if (not isinstance(targets, list) or not targets
            or any(not isinstance(t, str) or not t for t in targets)
            or len(set(targets)) != len(targets)
            or entry.get('resolved_target_count') != len(targets)
            or record.get('resolved_targets') != targets):
        raise Refusal('CENSUS_RESOLVED_TARGETS_UNPROVEN')
