"""c22 survey continuation after the owner's explicit 2026-12-06 decision.

No retry, repair, qualification or reference tolerance. Unknown failures and
shared dispatch/restore/capacity failures remain paused.
"""
from rc1_acceptance_review import audit_zero


def classify(failure, audit, members, summaries, event_failures):
    if not audit_zero(audit,members) or failure.get('active') is not False:
        return 'PAUSE','RECOVERY_UNPROVEN'
    reason=failure.get('failure','').strip().splitlines()[-1:]
    reason=reason[0] if reason else ''
    if failure.get('reason') or any(s.get('capacity_exhausted') is not False for s in summaries):
        return 'PAUSE','WATCHDOG_OR_TRACE_CAPACITY'
    if reason=='ValueError: B3_TRACE_REVIEW_INCOMPLETE':
        if (summaries and {s.get('identity',{}).get('rank') for s in summaries}==set(members)
                and event_failures and set(event_failures)<={'REFERENCE_MISMATCH','B3_QMM_REFERENCE_PREPARATION_FAILED'}):
            return 'CONTINUE','ITEM_REFERENCE_MISMATCH'
    if reason=='ValueError: ACCEPTANCE_SUITE_FAILED':
        return 'CONTINUE','ITEM_EFFECT_OR_EVIDENCE_FAILED'
    if ('B3_ACCEPTANCE_EVIDENCE_IMPLEMENTATION_PENDING' in reason
            and reason.startswith('RuntimeError: CLI_REJECTED:')):
        return 'CONTINUE','ITEM_ACCEPTANCE_UNIMPLEMENTED'
    return 'PAUSE','SHARED_OR_UNCLASSIFIED_FAILURE'
