"""Read-only startup check for an independently provisioned replacement.

The comparison has no restart, clean, cache invalidation or traffic release
authority. Only a private verification instance may accept tester requests.
"""
import os
import secrets

from fault_injection.b3.environment import fingerprint
from .service_dedicated_gate import read_record, save, lease
from .service_replicas import require, ordered_workers, frontend
from .service_ep_resident import POLICY, NAMES, review_sites

SCHEMA='q4.resident.originals.1'
ENV='DCAT_RESIDENT_REFERENCE_SHA256'


def declared():
    if ENV not in os.environ:
        return None
    value=os.environ[ENV]
    require(len(value)==64 and all(c in '0123456789abcdef' for c in value),'EP_REBIND_DIGEST')
    return value


def layout(view,name):
    """Keep the deployment, placement and actual reader identities, excluding run-local pins."""
    result=[]
    for x,s in zip(view['identity'],view['sites'],strict=True):
        inv=s['projection_inventory']
        slots=inv['expert_slots']
        replica={k:v for k,v in x['replica'].items() if k!='run'}
        require(s['rank']==x['rank']==slots['rank'] and x['boot']==s['boot']==slots['boot']
                and s['run']==x['replica']['run']==view['frontend']['run'],'EP_REBIND_SITE')
        result.append(dict(identity={k:x[k] for k in ('software','profile','runtime','versions',
                           'hardware','rank','tp','ep','eager','prefix','async_scheduling','capacity')},
                           replica=replica,manifest=inv['manifest'],encoding=slots['encoding'],
                           experts=slots['expert_count'],slots=slots['layers'],
                           dispatch={k:v for k,v in s['sites'][name]['dispatch'].items()
                                     if k not in ('binding','physical')}))
    return fingerprint(dict(name=name,workers=result,members=view['members'],
                            ingress=view['dedicated_ingress'],port=view['frontend']['port'],
                            scheduler=view.get('scheduler_sources')))


def bootset(view):
    ids=[view['api_boot'],*(x['boot'] for x in view['identity'])]
    require(len(ids)==5 and all(type(x) is str and x for x in ids) and len(set(ids))==5,
            'EP_REBIND_BOOT')
    return ids


def verify_origin(anchor,view,census,digest,name):
    require(name in NAMES and anchor['schema']==SCHEMA and anchor['name']==name and
            anchor['policy']==POLICY and fingerprint(anchor)==digest,'EP_REBIND_REFERENCE')
    run=view['frontend']['run']
    old=anchor['boots']
    require(run==census['run'] and run!=anchor['previous'] and len(old)==len(set(old))==5 and
            not set(old).intersection(bootset(view)),'EP_REBIND_GENERATION')
    require(view['dedicated'] is True and view['dedicated_ingress']['runtime_checked'] is True
            and view['phase']=='startup' and view['members']==anchor['members']
            and census['width']==2 and census['profile']=='q4' and census['apis']==[0]
            and not census['development_only'] and anchor['layout']==layout(view,name),
            'EP_REBIND_DEPLOYMENT')
    review_sites(census,view['identity'],view['sites'],name)


def checked_fields(anchor,view,rows,operation):
    run=view['frontend']['run']
    require(type(rows) is list and len(rows)==len(anchor['owners'])==4,'EP_REBIND_WORKERS')
    totals=[]
    for expected,x,s,row in zip(anchor['owners'],view['identity'],view['sites'],rows,strict=True):
        facts=s['projection_inventory']['expert_slots']
        require(row['rank']==expected['rank']==x['rank'] and row['boot']==x['boot'] and
                row['engine']==x['replica']['engine'] and row['run']==run and row['name']==anchor['name']
                and row['operation']==operation and row['inventory']==facts['sha256']
                and row['synchronized'] is True and row['idle'] is True,'EP_REBIND_RECEIPT')
        layers=row['layers']
        require(len(layers)==len(expected['layers'])==len(facts['layers'])>0,'EP_REBIND_COUNT')
        fields=nbytes=0
        for slot,a,b in zip(facts['layers'],expected['layers'],layers,strict=True):
            require(fingerprint(a)==fingerprint(b) and b['layer']==slot['layer'] and
                    b['physical_ids']==slot['physical_ids'] and set(b['fields'])=={'w13','w2'},
                    'EP_REBIND_MISMATCH_'+str(x['rank'])+'_'+str(slot['layer']))
            for part in b['fields'].values():
                fields+=len(part)
                nbytes+=sum(v['nbytes'] for v in part.values())
        totals.append(dict(rank=x['rank'],layers=len(layers),fields=fields,nbytes=nbytes,
                           readback=fingerprint(layers)))
    return dict(schema=SCHEMA,service=run,previous=anchor['previous'],operation=operation,
                reference=fingerprint(anchor),owners=totals,originals_match=True,
                counts_as_online_clean=False,recovery_proven=False,release_allowed=False,
                qualification_granted=False)


def read_worker(worker,data):
    """No operator-provided target, filesystem path or callable."""
    import torch
    from .service_dedicated_worker import environment, scope, ep_resident
    from fault_injection.b3.service_expert_scale_write import read_originals
    folder=environment()
    require(ep_resident() and set(data)=={'boots','hold'} and not hasattr(worker,'_dcat_recheck_done'),
            'EP_REBIND_ONCE')
    resident=worker._dcat_resident
    identity=worker._dcat_service_identity
    hold=data['hold']
    def guard():
        require(declared() is not None and hold['reference']==declared() and
                hold['action']=='read-originals' and hold['service']==identity['replica']['run'] and
                read_record(folder/'hold')==hold and not any((folder/k).exists() for k in
                ('open','permit.json','isolated')) and resident.names==scope()==(hold['name'],)
                and resident.args[2] is identity and resident.args[1] is worker.model_runner
                and resident.phase=='idle' and resident.reader is None and resident.binding is None,
                'EP_REBIND_HOLD')
        resident.check()
        row=worker.dcat_service('status',dict(boots=data['boots']))
        require(row['ok'] is row['synchronized'] is True and row['trace'] is row['binding'] is None
                and row['report']==dict(idle=True,pins=0),'EP_REBIND_IDLE')
        return row
    worker._dcat_recheck_done=True
    with torch.inference_mode():
        before=guard()
        columns=read_originals(*resident.args,expected=resident.expected,name=hold['name'])
        after=guard()
        require(before==after,'EP_REBIND_CHANGED')
        return dict(rank=after['rank'],engine=after['engine'],run=after['run'],boot=after['boot'],
                    operation=hold['operation'],name=hold['name'],inventory=resident.expected['sha256'],
                    layers=columns,synchronized=True,idle=True)


async def compare_start(control,view,digest):
    """Called before opening the private tester gate. No pause, release or retry."""
    g=control.gate
    d=control.d
    root=g.root
    anchor=read_record(root/'resident-origin.json')
    name,=control.resident_names
    verify_origin(anchor,view,control.census,digest,name)
    operation=secrets.token_hex(16)
    hold=dict(operation=operation,service=control.service,action='read-originals',
              reference=digest,name=name)

    def guard():
        require(control.current is control.failure is None and control.resident and not g.inflight
                and not g.accepted and not g.completed and not g.failed and not g.quarantined
                and control.generation==0 and declared()==digest and d.client is d.engine.engine_core
                and d.front==frontend(d.engine,d.args) and read_record(root/'hold')==hold
                and not any((root/p).exists() for p in ('isolated','open','permit.json'))
                and fingerprint(read_record(root/'resident-origin.json'))==digest,'EP_REBIND_GATE')
    async def call(method,*args):
        guard()
        results=await d.client.call_utility_all_async(method,*args)
        guard()
        require(type(results) in (list,tuple) and len(results)==2,'EP_REBIND_ENGINES')
        return results

    engine_states=[]
    async def check():
        state={}
        for method,value in (('is_running',True),('is_scheduler_paused',False),('has_work',False)):
            state[method]=list(await call(method))
            require(all(x is value for x in state[method]),'EP_REBIND_ENGINE_STATE')
        engine_states.append(state)
        rows=await control.rpc('status')
        require(len(rows)==4 and [r['rank'] for r in rows]==list(control.members) and
                all(r['ok'] is True and r['stage']=='status' and r['run']==control.service
                    and r['engine']==x['replica']['engine'] and r['synchronized'] is True and r['trace'] is r['binding'] is None and
                    r['report']==dict(idle=True,pins=0) and control.cache_ready(r,empty=True)
                    and r['boot']==control.boots[str(r['rank'])]
                    for r,x in zip(rows,view['identity'],strict=True)),'EP_REBIND_AUDIT')
        return rows

    with lease(root,True) as acquired:
        require(acquired and not (root/'hold').exists() and not (root/'resident-read.json').exists(),
                'EP_REBIND_EXCLUSIVE')
        save(root/'hold',hold)
        before=await check()
        raw=await call('collective_rpc','dcat_resident_readback',control.timeout,
                       (dict(hold=hold,boots=control.boots),),None)
        by_engine=dict(zip(d.front['engines'],raw,strict=True))
        ordered=ordered_workers(by_engine,(d.groups[0],d.groups[1]),control.boots)
        rows=[r for _,_,r in ordered]
        result=checked_fields(anchor,view,rows,operation)
        after=await check()
        api=await g.confirm(control.census,operation)
        guard()
        save(root/'resident-read.json',dict(summary=result,before=before,after=after,
                                             api=api,workers=rows,hold=hold,engine_states=engine_states))
        guard()
        (root/'hold').unlink()
        return result
