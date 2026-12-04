"""Evidence-tool policy: daily byte recovery never invents a measured canary."""
from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import AUTO,MEASURED,policy,core_recovered


def protocol(session):
    return policy(getattr(getattr(session,'client',None),'recovery_protocol',AUTO))


def automatic_canary(session,disabled):
    if protocol(session)==AUTO:return True
    if not core_recovered(disabled.get('recovery',{}),MEASURED):
        raise ValueError('MEASURED_CORE_RECOVERY_UNPROVEN')
    if disabled.get('recovery',{}).get('canary_exact') is not None:
        raise ValueError('MEASURED_MUST_NOT_CLAIM_AUTOMATIC_CANARY')
    return None
