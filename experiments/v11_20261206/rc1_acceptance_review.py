"""Review complete frozen-c22 cycles; never grant qualification by extraction alone."""
def suite_review(units,expected_units,members):
    if len(units)!=expected_units:return dict(status='INCOMPLETE',reason='MISSING_CYCLE',qualification_granted=False)
    owners=set();checks=[]
    for unit in units:
        if (unit.get('trace_status')!='GROUP_TRACES_VERIFIED' or
                sorted(r['rank'] for r in unit.get('counts',[]))!=sorted(members) or
                not all(r['passed'] for r in unit.get('counts',[])) or
                not unit.get('audit_zero') or not unit.get('duplicate_inject_refused')):
            return dict(status='FAILED',reason='CYCLE_PROOF_INCOMPLETE',qualification_granted=False)
        owners.add(unit['owner']);checks+=unit['checks']
    passed=(len(owners)>=2 and checks and all(c['restored'] for c in checks)
            and any(c['answer_changed'] or c['nonfinite'] for c in checks))
    return dict(status='EVIDENCE_COLLECTED' if passed else 'FAILED',checks=checks,owners=sorted(owners),
                qualification_granted=False,remaining=['installed_identity_review','negative_controls_review','registration'])


def audit_zero(value,members):
    rows=value.get('ranks',[])
    return (value.get('exit_code')==0 and sorted(r['rank'] for r in rows)==sorted(members) and
            all(r.get('ok') and r['value'].get('owner') is None and r['value'].get('recovery_required') is False and
                all(r['value'].get(k)==0 for k in ('active_hooks','method_pins','snapshots','pending','kv_leases',
                                                  'native_regions','hccl_state','hccl_buffer_bytes')) for r in rows))


def shown_targets(shown,members):
    ranks=shown.get('ranks',[])
    if sorted(r.get('rank') for r in ranks)!=sorted(members):raise ValueError('SHOW_RANK_SET')
    result={}
    for row in ranks:
        value=row.get('value',{})
        if row.get('ok') is not True:raise ValueError('SHOW_RANK_FAILED')
        if value.get('supported') is False:
            raise ValueError('SHOW_UNSUPPORTED:'+str(value.get('reason','UNSPECIFIED')))
        targets=value.get('targets')
        if not isinstance(targets,list) or not targets:raise ValueError('SHOW_TARGETS_MISSING')
        names=[t['name'] for t in targets]
        if len(set(names))!=len(names):raise ValueError('SHOW_TARGETS_DUPLICATE')
        result[row['rank']]=set(names)
    return result


