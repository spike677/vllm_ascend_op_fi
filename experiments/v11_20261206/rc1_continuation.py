"""Validate a Codex review decision; never infer permission from elapsed time."""
import copy
from rc1_acceptance_review import audit_zero


def resume_plan(original,checkpoint,failure,decision,failure_sha,audit):
    names={i['name'] for i in original['items']}
    if (decision.get('failure_sha256')!=failure_sha or decision.get('failed_item')!=failure.get('item') or
            decision.get('decision')!='continue_unaffected' or not decision.get('reason') or
            decision.get('scope') not in ('item','named_group') or not audit_zero(audit,original['members'])):
        raise ValueError('REVIEWED_CONTINUATION_REQUIRED')
    blocked=decision.get('blocked_names')
    if (not isinstance(blocked,list) or not blocked or len(set(blocked))!=len(blocked) or
            not set(blocked)<=names or failure['item'] not in blocked):
        raise ValueError('REVIEWED_BLOCKED_SET_REQUIRED')
    complete={n for n,v in checkpoint['items'].items() if v['status']=='COMPLETE'}
    if complete.intersection(blocked):raise ValueError('COMPLETED_EVIDENCE_CANNOT_BE_DISCARDED')
    failed={n for n,v in checkpoint['items'].items() if v['status']!='COMPLETE'}
    if not failed<=set(blocked):raise ValueError('FAILED_ITEM_CANNOT_BE_RETRIED_AUTOMATICALLY')
    plan=copy.deepcopy(original);plan['items']=[i for i in plan['items'] if i['name'] not in set(blocked)|complete]
    plan['reviewed_continuation']=decision
    return plan
