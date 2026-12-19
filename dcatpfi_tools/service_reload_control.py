"""One maintenance rehearsal, no fault grant, using a dedicated local controller."""
import asyncio
import secrets
from time import monotonic

from .service_dedicated_gate import lease, read_record, save
from .service_dedicated_single import frontend
from .service_replicas import require
from fault_injection.b3.environment import fingerprint


def review(control, rows, stage, operation, before=None):
    require(stage in ('before','after') and (before is None)==(stage=='before')
            and isinstance(rows,(tuple,list)) and len(rows)==len(control.members)>0
            and len(set(control.members))==len(control.members)
            and all(type(r) is int and r>=0 for r in control.members),'RELOAD_COUNT')
    if before is not None:
        # Disallow stale, partial or reordered references even when the tensor
        # contents of two replicas happen to be identical.
        review(control,before,'before',operation)
    for i,(rank,row) in enumerate(zip(control.members,rows,strict=True)):
        require(row['run']==control.service and row['operation']==operation and row['phase']==stage
                and type(row['rank']) is int and row['rank']==rank and row['boot']==control.boots[str(rank)]
                and row['synchronized'] is True and row['writes_by_tester']==0
                and row['qualification_granted'] is False and control.cache_ready(row,empty=stage=='after'),
                'RELOAD_RECEIPT')
        slots=row['slots']
        require(slots['referenced']==slots['declared']>0 and slots['entries']
                and slots['entries_sha256']==fingerprint(slots['entries'])
                and not slots['missing'] and not slots['rejected'],'RELOAD_SCOPE')
        require(row['source']==rows[0]['source'] and all(slots[k]==rows[0]['slots'][k]
                for k in ('manifest','selection','methods')),'RELOAD_PEERS')
        if before is not None:
            initial=before[i]
            prior=initial['slots']
            require(row['source']==initial['source'] and slots['binding']!=prior['binding']
                    and prior.get('expert_layouts')==slots.get('expert_layouts')
                    and all(prior[k]==slots[k] for k in ('methods','manifest','selection','entries',
                            'modules','declared','read_bytes')),'RELOAD_BYTES_OR_BINDINGS')


async def run(control,evidence):
    """Caller holds the ingress lease. Any partial result is terminal for this run."""
    g,d=control.gate,control.d
    op=secrets.token_hex(16)
    root=g.root
    hold=dict(operation=op,service=control.service,action='reference-reload')
    evidence.update(operation=op,calls=[],service=control.service,qualification_granted=False)
    save(root/'hold',dict(hold,stage='prepare'))

    async def call(method,*args):
        require(not (root/'isolated').exists() and d.client is d.engine.engine_core
                and d.front==frontend(d.engine,d.args),'RELOAD_FRONT')
        event=dict(method=method,start=monotonic())
        evidence['calls'].append(event)
        replies=await d.client.call_utility_all_async(method,*args)
        require(type(replies) in (tuple,list) and len(replies)==1,'RELOAD_ENGINES')
        event['elapsed']=monotonic()-event['start']
        if method!='collective_rpc':
            event['value']=replies[0]
        return replies[0]

    async def quiet(paused,empty=False):
        require(await call('is_scheduler_paused') is paused and await call('is_running') is True
                and await call('has_work') is False,'RELOAD_SCHEDULER')
        result=await control.rpc('status')
        evidence.setdefault('audits',[]).append(result)
        require([r['rank'] for r in result]==list(control.members) and all(
                r['boot']==control.boots[str(r['rank'])] and r['binding'] is None and r['trace'] is None
                and r['report']==dict(idle=True,pins=0) and r['synchronized'] is True
                and control.cache_ready(r,empty=empty) for r in result),'RELOAD_AUDIT')

    async def capture(stage):
        save(root/'hold',dict(hold,stage=stage))
        rows=await call('collective_rpc','dcat_reload_evidence',115,
                        (stage,dict(operation=op,boots=control.boots)),None)
        evidence[stage]=rows
        review(control,rows,stage,op,evidence['before'] if stage=='after' else None)

    evidence['begin']=await g.confirm(control.census,op)
    await quiet(False)
    require(await call('pause_generation','wait',False) is None,'RELOAD_PAUSE')
    await quiet(True)
    evidence['drain']=await g.confirm(control.census,op)
    await capture('before')
    await quiet(True)
    save(root/'hold',dict(hold,stage='native'))
    replies=await call('collective_rpc','dcat_reload_evidence',220,
                       ('native',dict(operation=op,boots=control.boots)),None)
    evidence['native']=replies
    require(type(replies) in (tuple,list) and len(replies)==len(control.members),'RELOAD_RETURNS')
    for rank,row in zip(control.members,replies,strict=True):
        require(type(row['rank']) is int and row['rank']==rank and row['run']==control.service
                and row['operation']==op and row['boot']==control.boots[str(rank)]
                and row['result'] is None and row['synchronized'] is row['context_restored'] is True
                and row['prior'] in ('own','empty') and row['context']==replies[0]['context']
                and row['context']['name']=='set_current_vllm_config','RELOAD_NATIVE_RECEIPT')
    evidence['native_returns']=[row['result'] for row in replies]
    require(await call('reset_prefix_cache',False,False) is True,'RELOAD_PREFIX')
    require(await call('reset_encoder_cache') is None,'RELOAD_ENCODER')
    await quiet(True,True)
    await capture('after')
    await quiet(True,True)
    evidence['checked']=await g.confirm(control.census,op)
    require(await call('resume_scheduler') is None,'RELOAD_RESUME')
    await quiet(False,True)
    evidence['end']=await g.confirm(control.census,op)
    require(evidence['end'][0]['accepted']==evidence['begin'][0]['accepted'],'RELOAD_TRAFFIC')


async def command(control, action, payload):
    """No write API is offered by the rehearsal instance."""
    from .service_control import Controller, reject
    if action=='status':
        return await Controller.command(control,action,payload)
    if action!='reference-reload' or payload!={'run':control.service}:
        return reject('RELOAD_CONTROL_ONLY')
    async with control.lock:
        if control.gate.quarantined:
            return control.failure
        if getattr(control,'_rehearsal',False):
            return reject('RELOAD_ALREADY_STARTED')
        control._rehearsal=True
        state={}
        root=control.gate.root
        try:
            with lease(root,True) as acquired:
                require(acquired and control.single and control.prefix and not control.v41
                        and control.current is None and control.groups==((0,1),)
                        and not any((root/p).exists() for p in ('hold','isolated','permit.json'))
                        and read_record(root/'open')==dict(run=control.service,generation=0),'RELOAD_EXCLUSIVE')
                (root/'open').unlink()
                await asyncio.wait_for(run(control,state),510)
                (root/'hold').unlink()
                save(root/'open',dict(run=control.service,generation=1))
                return dict(exit_code=0,evidence=state,rehearsal=True,qualification_granted=False)
        except BaseException as exc:
            control.failure=dict(exit_code=5,code=type(exc).__name__+':'+str(exc)[:200],
                    recovery_required=True,qualification_granted=False,evidence=state)
            control.gate.abort(exc)
            if not isinstance(exc,Exception):
                raise
            return control.failure
