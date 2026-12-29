"""Developer preflight for one fault's composition; never grants injection."""
CONDITIONS=('component_protocol','producer_consumer','sharing','unique_boundary','lifecycle_recovery')

def assess(fault,adapters):
    missing=[]
    patterns=fault.get('composition_patterns',[])
    if not patterns:missing.append('COMPOSITION_PATTERN_UNCONFIRMED')
    for pattern in patterns:
        adapter=adapters.get(pattern.get('adapter'))
        if adapter is None or pattern.get('pattern') not in adapter.get('declared_patterns',[]):
            missing.append('UNDECLARED_COMPOSITION:'+str(pattern.get('pattern')))
    checks=fault.get('conditions',{})
    for key in CONDITIONS:
        proof=checks.get(key,{})
        refs=proof.get('evidence',[])
        if proof.get('state')!='MATCHED' or not refs or any(
            not isinstance(ref,dict) or not ref.get('path') or len(ref.get('sha256',''))!=64 for ref in refs):
            missing.append(key)
    branches=fault.get('unresolved_dynamic_branches',[])
    if branches:missing.append('UNRESOLVED_DYNAMIC_BRANCH')
    return dict(public_name=fault['public_name'],internal_name=fault['internal_name'],
        state='STATIC_CONFIRMABLE_ROLE_TRIAL_REQUIRED' if not missing else 'NOT_OPEN',
        missing=missing,eligible_for_role_trial=not missing,open=False,
        runtime_trial='NOT_RUN',qualification_granted=False)

def assess_all(faults,adapters):
    keys=[(x['public_name'],x['internal_name']) for x in faults]
    if len(keys)!=len(set(keys)):raise ValueError('DUPLICATE_FAULT_COMPOSITION')
    return [assess(fault,adapters) for fault in faults]
