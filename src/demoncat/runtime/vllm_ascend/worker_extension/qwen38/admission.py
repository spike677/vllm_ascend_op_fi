"""Per-item bootstrap decisions; does not grant TP qualification or install sites."""

def partition(names, actual, assessment):
    available=[];unavailable={}
    for name in names:
        report=assessment(name)
        reasons=[]
        if actual.get('eager') is not True:reasons.append('EAGER_EXECUTION_REQUIRED')
        if report is not None:
            reasons.extend(report['technical']['reasons'])
            if not report['technical']['applicable'] and not reasons:reasons.append('TECHNICAL_REVIEW_REFUSED')
        else:
            # Acceptance-only legacy combinations remain TP2/serial.
            if actual.get('tp')!=2:reasons.append('TP_NOT_VALIDATED')
            allowed_seqs=8 if name=='quant.batch_shared_scale' else 1
            if actual.get('max_num_seqs')!=allowed_seqs:reasons.append('SCHEDULER_PROFILE_NOT_VALIDATED')
        if 'TECHNICAL_CONSTRAINT_MISMATCH:tp' in reasons:reasons.append('TP_NOT_VALIDATED')
        if reasons:
            unavailable[name]=dict(status='MECHANISM_NOT_APPLICABLE',mechanism=name,
                reasons=sorted(set(reasons)),message='当前环境不适用（TP 未验证）' if 'TP_NOT_VALIDATED' in reasons else '当前环境不适用',
                qualification_granted=False,environment_admission=report)
        else:available.append(name)
    return available,unavailable
