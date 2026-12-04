"""Resolve all historical originals before A2 re-registration; grant nothing."""
import argparse,hashlib,json
from pathlib import Path


def check(plan,index,source,output):
    plan,index,source,output=map(Path,(plan,index,source,output))
    planned=json.loads(plan.read_bytes());data=json.loads(index.read_bytes())
    # Index layouts are deliberately not guessed. Supply a mechanism->directory
    # mapping resolved from the checked release index to this read-only tool.
    if not isinstance(data,dict) or set(data)!=set(r['mechanism'] for r in planned['items']):
        raise ValueError('EXACT_49_ACCEPTANCE_DIRECTORY_MAP_REQUIRED')
    from dcatpfi_tools.records import verify_evidence
    items=[]
    for item in planned['items']:
        base=(source/data[item['mechanism']]).resolve()
        if not base.is_relative_to(source.resolve()):raise ValueError('ACCEPTANCE_DIRECTORY_ESCAPE')
        p=base/'final-record.json';record=json.loads(p.read_bytes())
        if record['mechanism']!=item['mechanism']:raise ValueError('ACCEPTANCE_MECHANISM_MISMATCH')
        if record['implementation_sha256']!=item['prior_acceptance_implementation_sha256']:
            raise ValueError('ACCEPTANCE_IMPLEMENTATION_MISMATCH')
        if sorted(record['resolved_targets'])!=sorted(item['prior_targets_for_comparison']):
            raise ValueError('ACCEPTANCE_TARGETS_MISMATCH')
        verify_evidence(record,base)
        items.append(dict(mechanism=item['mechanism'],path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            status='HISTORICAL_ORIGINALS_VERIFIED_ONLY',current_identity_pass=False))
    result=dict(status='HISTORICAL_INPUTS_VERIFIED_NOT_CURRENT_PASS',items=items,
        implementation_sha256=planned['implementation_sha256'],qualification_granted=False)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return dict(status=result['status'],count=len(items))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('plan','index','source','output'):p.add_argument('--'+name,required=True)
    print(json.dumps(check(**vars(p.parse_args()))))
