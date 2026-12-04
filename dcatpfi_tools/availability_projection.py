"""Candidate host projection of trusted per-rank bootstrap availability.

Empty fault availability is not an engine-start failure. This inventory cannot
enable a fault: available entries still require live ProductClient capabilities.
"""
from copy import deepcopy

def project(rows,*,mechanisms,tp,model_ready):
    if type(tp)is not int or tp<1 or type(model_ready)is not bool:
        raise ValueError('AVAILABILITY_DEPLOYMENT_INVALID')
    if type(mechanisms)is not list or not mechanisms or any(type(n)is not str or not n for n in mechanisms) or len(set(mechanisms))!=len(mechanisms):
        raise ValueError('AVAILABILITY_EXPLICIT_NAMES_REQUIRED')
    if type(rows)is not list or len(rows)!=tp or any(type(r)is not dict or type(r.get('rank'))is not int for r in rows) or sorted(r['rank'] for r in rows)!=list(range(tp)):
        raise ValueError('AVAILABILITY_ALL_RANKS_REQUIRED')
    normalized=[]
    for row in sorted(rows,key=lambda r:r['rank']):
        available=row.get('configured');unavailable=row.get('unavailable')
        if type(available)is not list or len(set(available))!=len(available) or type(unavailable)is not dict:
            raise ValueError('AVAILABILITY_RANK_SCHEMA')
        if set(available)&set(unavailable) or set(available)|set(unavailable)!=set(mechanisms):
            raise ValueError('AVAILABILITY_EXACT_COVERAGE_REQUIRED')
        for name,item in unavailable.items():
            if type(item)is not dict or item.get('mechanism')!=name or item.get('status')!='MECHANISM_NOT_APPLICABLE' or item.get('qualification_granted')is not False or not item.get('reasons'):
                raise ValueError('AVAILABILITY_REASON_REQUIRED')
        normalized.append((set(available),unavailable))
    first=normalized[0]
    # Rank-local observations can differ; the admission decision and reason set
    # must still agree across the actual group.
    def decision(value):return value[0],{n:sorted(r['reasons']) for n,r in value[1].items()}
    if any(decision(value)!=decision(first) for value in normalized[1:]):
        raise ValueError('AVAILABILITY_RANK_DECISION_MISMATCH')
    items=[]
    for name in mechanisms:
        if name in first[0]:
            items.append(dict(mechanism=name,status='LIVE_CAPABILITIES_REQUIRED',qualification_granted=False))
        else:items.append(deepcopy(first[1][name]))
    return dict(schema='dcat.bootstrap.availability.v1',model_inference_ready=model_ready,
        fault_configuration_available=bool(first[0]),configured_count=len(first[0]),unavailable_count=len(first[1]),
        items=items,qualification_granted=False,
        note='No minimum available-fault count. Model readiness is independent; inject still requires live capability and lifecycle gates.')
