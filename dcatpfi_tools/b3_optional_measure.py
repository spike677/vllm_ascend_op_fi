"""Optional client-side fixed-reference scoring around ordinary inject/clean.

Every raw measurement stays in its own operation directory. The pointer is a
checkpoint, not evidence. It binds clean's report to the same owner/generation.
"""
import hashlib
import json
from pathlib import Path
import uuid


def store(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8');temporary.replace(path)


def owners(response):
    rows=response.get('ranks',[])
    if response.get('exit_code')!=0 or not rows or not all(r.get('ok') for r in rows):
        raise ValueError('B3_MEASURE_OWNER_UNPROVEN')
    if len({r['rank'] for r in rows})!=len(rows):raise ValueError('B3_MEASURE_DUPLICATE_RANK')
    return [dict(rank=r['rank'],owner=r['value'].get('owner'),generation=r['value'].get('generation'),
        recipe=(r['value'].get('recipe') or {}).get('name')) for r in sorted(rows,key=lambda r:r['rank'])]


def run(values,routed,request,execute,base,root,measure_factory=None):
    from .b3_effect import Measure
    factory=measure_factory or Measure
    key=hashlib.sha256((base+'\n'+str(values.name)).encode()).hexdigest()
    pointer=Path(root)/'measurements'/(key+'.json')
    if values.verb=='inject' and getattr(values,'measure',False):
        before=owners(request('status',{}))
        if any(r['owner'] is not None for r in before):
            return execute(routed,request)  # preserve the ordinary duplicate-inject refusal
        info=request('inspect',dict(name=routed.name))
        if info.get('exit_code')!=0:return info
        if info.get('measurement_policy_unavailable'):
            return dict(exit_code=4,code='B3_MEASUREMENT_POLICY_UNAVAILABLE',state_unchanged=True)
        policy=info.get('recovery_check','bitwise')
        session=Path(root)/'measurements'/('session-'+uuid.uuid4().hex)
        measurement=factory(base,session,values.name,policy)
        record=dict(public_name=values.name,session=str(session.resolve()),state='BASELINE',recovery_check=policy)
        try:measurement.run('baseline')
        except Exception as error:
            return dict(exit_code=5,code='B3_OPTIONAL_BASELINE_FAILED',state_unchanged=True,
                measurement=dict(status='FAILED',reason=str(error),session=str(session)))
        result=execute(routed,request)
        if result.get('exit_code')!=0:
            store(session/'operation.json',dict(record,state='INJECT_REFUSED',control=result))
            return result
        try:record.update(state='ACTIVE',owners=owners(result))
        except Exception as error:
            result.update(exit_code=5,code='B3_MEASURE_OWNER_UNPROVEN',injection_completed=True,
                measurement=dict(status='FAILED',reason=str(error),session=str(session)))
            store(session/'inject-result.json',result);return result
        try:
            store(session/'operation.json',record);store(pointer,record)
            effect=measurement.run('measure')
            status=request('status',{})
            if owners(status)!=record['owners']:
                raise ValueError('B3_MEASURE_ACTIVE_IDENTITY_CHANGED')
            result['measurement']=effect
            result['measurement_targets']=status['ranks']
        except Exception as error:
            result.update(exit_code=5,code='B3_OPTIONAL_MEASUREMENT_FAILED',injection_completed=True,
                measurement=dict(status='FAILED',reason=str(error),session=str(session)))
        try:store(session/'inject-result.json',result)
        except OSError as error:
            result.update(exit_code=5,code='B3_MEASUREMENT_RECORD_WRITE_FAILED',injection_completed=True,
                measurement=dict(status='FAILED',reason=str(error),session=str(session)))
        return result
    if values.verb=='clean' and pointer.exists():
        try:
            record=json.loads(pointer.read_bytes())
            if not isinstance(record,dict):raise ValueError('checkpoint is not an object')
        except (OSError,ValueError) as error:
            result=execute(routed,request)
            result['measurement']=dict(status='NOT_RUN',reason='B3_MEASURE_CHECKPOINT_UNREADABLE',detail=str(error))
            return result
        if record.get('state')!='ACTIVE':return execute(routed,request)
        # Always leave standard clean available; a stale/mismatched measurement
        # session must not prevent service recovery or borrow another owner.
        try:matched=owners(request('status',{}))==record['owners']
        except Exception:matched=False
        result=execute(routed,request)
        if result.get('exit_code')!=0:return result
        if not matched:
            result['measurement']=dict(status='NOT_RUN',reason='B3_MEASURE_SESSION_OWNER_MISMATCH')
        else:
            try:
                result['measurement']=factory(base,record['session'],values.name,record['recovery_check']).run('report')
                if result['measurement']['status']=='RECOVERY_OUTSIDE_OBSERVED_RANGE':
                    result.update(exit_code=5,code='B3_MEASURE_RECOVERY_OUTSIDE_HEALTHY_RANGE',clean_completed=True)
            except Exception as error:
                result.update(exit_code=5,code='B3_OPTIONAL_RECOVERY_MEASUREMENT_FAILED',clean_completed=True,
                    measurement=dict(status='FAILED',reason=str(error),session=record['session']))
        record.update(state='CLEANED',measurement=result.get('measurement'))
        try:
            store(Path(record['session'])/'clean-result.json',result);store(pointer,record)
        except (OSError,KeyError) as error:
            result.update(exit_code=5,code='B3_MEASUREMENT_RECORD_WRITE_FAILED',clean_completed=True,
                measurement=dict(status='FAILED',reason=str(error)))
        return result
    return execute(routed,request)
