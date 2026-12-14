"""All-rank single-site experiment on an isolated, administrator-owned deployment."""
from .position_groups import require
from .records import digest


def run(spec,facts,call,write):
    name=spec['name']
    site=spec['site']
    active={r['rank']:r['pid'] for r in facts}
    require(len(active)==len(facts) and sorted(active)==spec['participants'],'IDENTITY')
    def change(action):
        rows=call('rpc',action)
        write(action,rows)
        require(len(rows)==len(active) and {w['rank']:w['pid'] for w in rows}==active,'WORKER_DRIFT')
        return rows
    def control(action):
        require(call(action,None),'SCHEDULER_'+action)
    def infer(key):
        choices=call('infer',None)
        write(key,choices)
        require(choices,'EMPTY_REPLY')
        return choices
    base=infer('base')
    require(infer('repeat')==base,'UNSTABLE_BASELINE')
    control('pause')
    armed=change('arm')
    fault=None
    errors=[w['error'] for w in armed if 'error' in w]
    if not errors:
        control('resume')
        try:
            fault=infer('fault')
        except Exception as exc:
            errors.append(str(exc))
            write('fault-error',errors)
        control('pause')
    closed=change('close')
    require(all(w.get('site')==site and w.get('name')==name and w.get('restored') and not w.get('error')
                for w in closed),'RECOVERY_REQUIRED_KEEP_PAUSED')
    control('resume')
    after=infer('after')
    require(after==base,'RECOVERY_MISMATCH')
    require(call('health',None),'UNHEALTHY')
    for w in closed:
        owner=spec['owners'][w['rank']]
        require(owner!=bool(w.get('non_owner')) and w['failed']==0,'RANK_EVIDENCE')
        require(w['writes']==w['reads'] and (w['writes']>0 and w['changed']>0 if owner else
                w['writes']==w['changed']==0),'READ_OR_WRITE_EVIDENCE')
    require(not errors,'TRIAL_FAILED')
    return dict(spec=spec,workers=closed,changed=fault!=base,restored=True,
                evidence=digest([spec,base,armed,fault,closed,after]),qualification_granted=False)
