"""Server queue policy: diagnose/clean/pause only; repairs require review.

Monotonic timestamps and measured normal durations come from the executor.
No product imports or retries, so this module is CPU-testable without a device.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import datetime
from pathlib import Path


@dataclass(frozen=True)
class Timing:
    request_seconds: float
    controls_seconds: dict
    heartbeat_seconds: float
    evidence: dict

    def __post_init__(self):
        if self.request_seconds <= 0 or self.heartbeat_seconds <= 0:
            raise ValueError('QUEUE_TIMING_NOT_CALIBRATED')
        if not self.controls_seconds or any(v <= 0 for v in self.controls_seconds.values()):
            raise ValueError('QUEUE_CONTROL_TIMING_NOT_CALIBRATED')
        if not self.evidence:
            raise ValueError('QUEUE_TIMING_EVIDENCE_REQUIRED')


class ControllerHeartbeat:
    """Keep the last valid timestamp across a torn read, never extend its age."""
    def __init__(self, timeout, now):
        self.timeout = timeout
        self.last_valid = now

    def observe(self, raw, now):
        try:
            state = json.loads(raw)
            stamp = datetime.datetime.fromisoformat(state.get('heartbeat_utc') or state['updated_utc'])
            if stamp.tzinfo is None:
                raise ValueError('HEARTBEAT_TIMEZONE_REQUIRED')
            when = stamp.timestamp()
            if when > now + 5:
                raise ValueError('HEARTBEAT_IN_FUTURE')
            self.last_valid = min(now, when)
            valid = True
        except (ValueError, KeyError, TypeError, AttributeError):
            valid = False
        if now - self.last_valid > self.timeout:
            return 'CONTROLLER_HEARTBEAT_STOPPED' if valid else 'CONTROLLER_HEARTBEAT_UNREADABLE'
        return None


def hang_reason(timing, *, now, waiting, last_progress, heartbeat,
                capacity_wait=False, kv_usage=None, npu_idle=None,
                control=None, control_started=None):
    if now - heartbeat > timing.heartbeat_seconds:
        return 'HEARTBEAT_STOPPED'
    if waiting and now - last_progress > max(5 * timing.request_seconds, 300):
        return 'REQUEST_PROGRESS_STOPPED'
    if capacity_wait and waiting and (kv_usage == 0 or npu_idle is True):
        return 'CAPACITY_WITHOUT_WORK'
    if control is not None:
        if control not in timing.controls_seconds or control_started is None:
            raise ValueError('QUEUE_CONTROL_TIMING_UNKNOWN')
        if now - control_started > timing.controls_seconds[control] * 10:
            return 'CONTROL_TIMEOUT'
    return None


def safe_cleanup(*, active, collect, clean, stop, write):
    """Callbacks are owned by the validated executor, never supplied by RPC.

    Diagnostics failing cannot suppress cleanup. Missing evidence of successful
    clean is failure; the executor's stop callback checks the test-container ID.
    """
    result = dict(status='HUNG', queue='PAUSED', diagnostics={}, recovery='NOT_REQUIRED')
    try:
        result['diagnostics'] = collect()
    except Exception as exc:
        result['diagnostics'] = dict(error=repr(exc))
    if active is not False:
        try:
            receipt = clean()
            result['clean'] = receipt
            restored = receipt.get('exit_code') == 0 and receipt.get('all_ranks_restored') is True
        except Exception as exc:
            result['clean'] = dict(error=repr(exc))
            restored = False
        result['recovery'] = 'PROVEN' if restored else 'UNPROVEN'
        if not restored:
            try:
                result['stop'] = stop()
            except Exception as exc:
                result['stop'] = dict(error=repr(exc))
    write(result)
    return result


def rejected_without_state(receipt, audit, members):
    """A host refusal alone is insufficient: require every Worker to be idle."""
    if (receipt.get('exit_code') != 4 or receipt.get('state_unchanged') is not True
            or audit.get('exit_code') != 0):
        return False
    rows = audit.get('ranks', [])
    if (len(rows) != len(members) or any(type(r.get('rank')) is not int for r in rows)
            or sorted(r['rank'] for r in rows) != sorted(members)):
        return False
    keys = ('active_hooks', 'method_pins', 'snapshots', 'pending', 'kv_leases', 'native_regions')
    return all(r.get('ok') is True and r.get('value', {}).get('owner', 'missing') is None
               and r['value'].get('recovery_required') is False
               and all(r['value'].get(k) == 0 for k in keys) for r in rows)


def target_counts_valid(row):
    targets=row.get('targets',[])
    if row.get('failure') or not targets:return False
    guards=row.get('vocabulary_guards',{})
    for target in targets:
        nonowner=(row.get('recipe',{}).get('handler')=='vocabulary_zero' and
                  guards.get(target['name'])=='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK')
        if (target['failed']!=0 or target['consumed']<=0 or
                not (target['applied']==0 if nonowner else target['applied']>0)):
            return False
    return True


def review_passes(checks,counts,audits,members):
    def complete(rows):return sorted(r['rank'] for r in rows)==sorted(members)
    return (bool(checks) and all(c['restored'] for c in checks) and
            any(c['answer_changed'] or c['nonfinite'] for c in checks) and
            complete(counts) and all(c['passed'] for c in counts) and
            any(c.get('applied',0)>0 for c in counts) and complete(audits) and
            all(a['clean'] is True and a['recovery_required'] is False for a in audits))


def completion_state(items, checkpoints):
    """A boundary stop is not completion; preserve the exact remaining order."""
    names = [item['name'] for item in items]
    if not names or len(set(names)) != len(names):
        raise ValueError('QUEUE_UNIQUE_NONEMPTY_PLAN_REQUIRED')
    remaining = [name for name in names if checkpoints.get(name, {}).get('status') != 'COMPLETE']
    return dict(phase='PAUSED_AT_ITEM_BOUNDARY' if remaining else 'COMPLETED',
                completed=[name for name in names if name not in remaining],remaining=remaining)


class Checkpoints:
    def __init__(self, root, source_manifest_sha256, expected_ranks):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.source = source_manifest_sha256
        self.ranks = sorted(expected_ranks)
        if not self.ranks or len(set(self.ranks)) != len(self.ranks):
            raise ValueError('QUEUE_GROUP_IDENTITY_REQUIRED')
        if len(self.source) != 64:
            raise ValueError('QUEUE_SOURCE_IDENTITY_REQUIRED')
        self.path = self.root / 'queue-state.json'
        self.state = json.loads(self.path.read_bytes()) if self.path.exists() else dict(
            source_manifest_sha256=self.source, expected_ranks=self.ranks, phase='READY', items={})
        if self.state['source_manifest_sha256'] != self.source or self.state['expected_ranks'] != self.ranks:
            raise ValueError('QUEUE_SOURCE_IDENTITY_CHANGED')

    def save(self):
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state, indent=2), encoding='utf8')
        tmp.replace(self.path)

    def complete(self, name, evidence, audit):
        if (not audit or not all(r.get('clean') is True and r.get('recovery_required') is False for r in audit)
                or sorted(r['rank'] for r in audit) != self.ranks):
            raise ValueError('QUEUE_AUDIT_INCOMPLETE')
        files = {}
        for path in evidence:
            file = Path(path).resolve()
            file.relative_to(self.root.resolve())
            files[str(file.relative_to(self.root.resolve()))] = file_sha(file)
        if not files:
            raise ValueError('QUEUE_EVIDENCE_MISSING')
        item = self.state['items'].setdefault(name, {})
        item.update(status='COMPLETE', files=files, audit=audit)
        self.save()

    def verify_completed(self):
        for item in self.state['items'].values():
            if item.get('status') == 'COMPLETE':
                for path, sha in item['files'].items():
                    if file_sha(self.root / path) != sha:
                        raise ValueError('QUEUE_EVIDENCE_CHANGED')

    def record_failure(self, name, reason):
        item = self.state['items'].setdefault(name, {})
        item.update(status='PAUSED', reason=reason)
        self.state['phase'] = 'PAUSED'
        self.save()

    def reviewed_repair(self, name, *, category, scope, reason, patch_sha256):
        """Called by Codex after diagnosis, never by the automatic loop."""
        if category not in ('configuration', 'tool', 'product') or scope not in ('item', 'shared'):
            raise ValueError('QUEUE_REVIEW_CLASSIFICATION_REQUIRED')
        if len(patch_sha256) != 64 or not reason:
            raise ValueError('QUEUE_REVIEW_EVIDENCE_REQUIRED')
        item = self.state['items'][name]
        repairs = item.setdefault('repairs', [])
        if len(repairs) >= 2:
            item.update(status='BLOCKED', scope=scope)
            self.state['phase'] = 'BLOCKED_SHARED' if scope == 'shared' else 'READY_OTHER_ITEMS'
            self.save()
            return False
        repairs.append(dict(category=category, scope=scope, reason=reason, patch_sha256=patch_sha256))
        item.update(status='RETEST_THIS_ITEM', scope=scope)
        self.save()
        return True


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()
