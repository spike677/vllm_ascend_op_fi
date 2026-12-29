"""Record the first injection failure; the host drains and runs standard clean."""
from .daily_policy import enabled, warn


def defer(runtime, error):
    if not enabled(runtime):
        return False
    reason = str(error) or type(error).__name__
    runtime.failure = runtime.failure or reason
    runtime.daily_suspended = True
    runtime.auto_clean_pending = runtime.failure
    warn(runtime, 'INJECTION_SUSPENDED_AUTOMATIC_CLEAN_PENDING', reason=runtime.failure)
    return True


def unproven(runtime, reason, **details):
    if not enabled(runtime):
        return False
    warn(runtime, 'CONSUMPTION_UNPROVEN', reason=reason, **details)
    return True
