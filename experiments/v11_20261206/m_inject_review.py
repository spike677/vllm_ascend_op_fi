"""Independent criteria for M representative inject receipts."""
def review_inject(result,negative):
    evidence=result.get('verification',{})
    if negative:
        if not (result.get('exit_code')==4 and result.get('automatic_clean') is True
                and result.get('recovery_proven') is True and result.get('service_healthy') is True
                and not result.get('recovery_required')
                and evidence.get('baseline',{}).get('output_sha256')
                and evidence['baseline']['output_sha256']==evidence.get('restored',{}).get('output_sha256')):
            raise ValueError('M_NEGATIVE_CLEAN_RECOVERY_NOT_PROVEN')
        reason=str(result.get('code',''))
        if not (reason=='M2_ZERO_HIT' or reason.startswith(('M2_ZERO_HIT:','M2_CONSUMER_NOT_OBSERVED:'))):
            raise ValueError('M_NEGATIVE_UNEXPECTED_REASON:'+str(result.get('code')))
    elif not (result.get('exit_code')==0 and evidence.get('status')=='HIT_AND_CONSUMER_PROVEN'):
        raise ValueError('M_INJECT_HIT_CONSUMPTION_NOT_PROVEN:'+str(result.get('code')))
    return True

