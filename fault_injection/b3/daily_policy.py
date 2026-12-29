"""Daily source observations are warnings; structural and live guards remain."""

SOURCE_KEYS = frozenset(('quant.dynamic', 'gdn.device', 'gdn.kernel'))


def enabled(runtime):
    return (getattr(runtime, 'mode', None) == 'daily'
            and getattr(runtime, 'contract_store', None) is None)


def warn(runtime, code, **details):
    rows = getattr(runtime, 'daily_warnings', None)
    if rows is None:
        rows = runtime.daily_warnings = []
    entry = dict(code=code, **details)
    if entry not in rows:
        runtime.daily_warning_count=getattr(runtime,'daily_warning_count',0)+1
        rows.append(entry)
        del rows[:-128]
    return entry


def source_warning(runtime, key, observation):
    if not enabled(runtime):
        return False
    warn(runtime, 'SOURCE_IDENTITY_UNVALIDATED', key=key,
         actual_sha256=observation.get('actual'), expected_sha256=observation.get('expected'))
    return True
