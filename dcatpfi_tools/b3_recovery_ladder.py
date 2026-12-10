"""PLAN-v1.1 recovery sequencing; callbacks must return all-worker evidence."""


def complete(receipt, members):
    rows = receipt.get('workers', [])
    return (sorted(r.get('rank') for r in rows) == sorted(members)
        and all(all(r.get(k) is True for k in
            ('disarmed', 'events_settled', 'rollback_exact', 'request_state_resolved')) for r in rows)
        and all(receipt.get(k) is True for k in
            ('fresh_request', 'function_check_passed', 'persistent_errors_absent')))


async def recover(actions, members, previous_boot_ids, *, record):
    events = []
    async def call(name, **kwargs):
        try:
            value = await getattr(actions, name)(**kwargs)
        except Exception as error:
            value = dict(error=type(error).__name__ + ':' + str(error))
        event = dict(action=name, receipt=value)
        events.append(event)
        await record(event)
        return value

    first = await call('cleanup')
    if complete(first, members):
        return dict(recovery_mode='CLEAN_ROLLBACK', recovered=True, events=events)
    if first.get('correctable_cause') == 'ACTIVE_REQUESTS' and first.get('cause_evidence'):
        correction = await call('drain_active_requests', evidence=first['cause_evidence'])
        if correction.get('drained') is True:
            second = await call('cleanup')
            if complete(second, members):
                return dict(recovery_mode='STATE_RESET', recovered=True, events=events)
    rebuilt = await call('rebuild_instance')
    if rebuilt.get('old_instance_stopped') is True and rebuilt.get('all_groups_recreated') is True:
        bound = await call('bind_all')
        boots = bound.get('boot_ids', {})
        if (bound.get('all_bound') is True and set(boots) == set(previous_boot_ids)
            and all(boots[r] and boots[r] != previous_boot_ids[r] for r in previous_boot_ids)):
            warmed = await call('fixed_warmup')
            if warmed.get('completed') is True:
                checked = await call('function_check')
                if complete(checked, members):
                    return dict(recovery_mode='SERVICE_REBUILD', recovered=True, events=events,
                        first_failure=first, previous_boot_ids=previous_boot_ids, boot_ids=boots)
    paused = await call('pause_instance')
    return dict(recovery_mode='UNRECOVERED', recovered=False, events=events,
                first_failure=first, instance_paused=paused.get('paused') is True)
