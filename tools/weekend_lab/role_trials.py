"""Run the actual engineering control operation once for each selected role."""
from pathlib import Path
import json,time

def receipt_code(reply):
    if reply.get('code'):return reply['code']
    ranks=reply.get('ranks',[])
    if reply.get('exit_code')==4 and sorted(r['rank'] for r in ranks)==[0,1] and all(
        r.get('ok') is False and r.get('code') for r in ranks):
        return 'RANK_REJECTION:'+json.dumps({r['rank']:r['code'] for r in ranks},sort_keys=True)
    return 'MISSING_CONTROL_CODE'

def trials(call,save,audit):
    plan=json.loads(Path('plan.json').read_bytes())
    bootstrap=call('/b3/control',dict(action='list',payload={}))
    assert sorted(r['rank'] for r in bootstrap['ranks'])==[0,1]
    save('bootstrap',bootstrap)
    output=[]
    for i,row in enumerate(plan['rows']):
        if 'resume_subset' in plan and row['internal_name'] not in plan['resume_subset']:continue
        if (plan.get('skip_native') and row['public_name']=='comm.allreduce_quant.native') or (plan.get('only_native') and row['public_name']!='comm.allreduce_quant.native'):continue
        internal=row['internal_name'];role=row['role']
        save('state',dict(phase=internal,index=i,time=time.time()))
        a=audit()
        bindings=call('/collective_rpc',dict(method='demoncat_b3',args=['role_bindings',dict(name=internal)],timeout=150))
        save('binding-'+internal,bindings)
        assert sorted(r['rank'] for r in bindings['results'])==[0,1]
        reply=call('/b3/control',dict(action='trial_role',payload=dict(name=internal,role=role,owner='blue-%d'%i)),timeout=420)
        save('trial-'+internal,reply)
        assert not reply.get('cache_hit') and not reply.get('qualification_granted')
        if reply.get('recovery_required'):raise RuntimeError('REBUILD_REQUIRED:'+internal)
        after=audit()
        save('audit-'+internal,dict(before=a,after=after))
        output.append(dict(name=internal,exit_code=reply['exit_code'],code=receipt_code(reply),recovery=reply.get('recovery_proven')))
        save('results',output)
