"""Reconcile sampled detail with continuous counters in the isolated saturation exercise."""
import hashlib
import json

from . import visual_cases as cases
from .dedicated_review import require


def plan(profile,images,record):
    require(profile['protocol'] in ('q4-dp-queries','q4-ep-stack','q4-combined')
            and profile['model']=='q4' and profile['api_count']==1
            and profile['exercise']==cases.SATURATION_SOAK,'CONTINUITY_PROFILE')
    # The precheck digests the input AFTER ChatCompletionRequest.model_validate.
    # Q4 check_tool_usage fills tool_choice in place. The client serializes a
    # fresh request, before that validator runs. Verify both domains exactly.
    payloads=[cases.saturation_request(images,i) for i in range(17)]
    require(all('tools' not in x and 'tool_choice' not in x for x in payloads),'CONTINUITY_TOOLS')
    def digest(x):
        return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
    wire=[digest(x) for x in payloads]
    parsed=[digest(dict(x,tool_choice='none')) for x in payloads]
    require(len(set(wire))==len(set(parsed))==17 and record==dict(protocol=cases.SATURATION_SOAK,
            hashes=parsed,dcat=cases.saturation_waves(False),registry=cases.saturation_waves(True)),
            'CONTINUITY_PLAN')
    return dict(record,hashes=wire,parsed_hashes=parsed)


def final_reads(apis,opened,prepared,previous,final,key,layout):
    from dcatpfi_tools.service_replicas import merge_views
    from fault_injection.b3.service_snapshot_ownership import Owners
    owners=Owners.bind(merge_views(apis),apis[0]['identity'])
    require([item['rank'] for item in prepared]==list(owners.members),'CONTINUITY_DRAIN')
    if layout is not None:
        from fault_injection.b3.environment import fingerprint
        from .saturation_expert_review import last_read
        dispatch=opened['discovery'][str(owners.members[0])]['dispatch']
        epoch=fingerprint([key,opened['operation'],layout.identity])
        require(dispatch['layer_axis']=='ep_stack.1' and dispatch['mode']=='saturation','CONTINUITY_DISPATCH')
        return last_read(previous,prepared,final,owners=owners,layout=layout,epoch=epoch,
                         paths=dispatch['paths'],k=dispatch['k'])
    return qsa_tail(previous,[r['report'] for r in prepared],final,
                    [w['replica']['engine'] for w in apis[0]['identity']])


def qsa_tail(previous,prepared,final,engines):
    out=[]
    for engine,prev,ready,after in zip(engines,previous,prepared,final,strict=True):
        phases=(prev,ready,after)
        axes=[v['replica_axis'] for v in phases]
        require(all(axis['engine']==engine for axis in axes),'CONTINUITY_ENGINE')
        counts=[axis['dummy'] for axis in axes]
        # No business data may change. Even after retention fills, the total
        # omitted count and every per-reader counter must remain identical.
        # Session.execute records no_forward only for zero scheduled tokens
        # AND an empty per-request schedule. The last empty scheduler tick
        # can close after status; retain it separately from synthetic runs.
        empty=[axis['no_forward'] for axis in axes]
        normalized=[dict(v,replica_axis=dict(v['replica_axis'],dummy=0,no_forward=0)) for v in phases]
        require(all(type(n) is int and n>=0 for n in counts+empty) and counts==sorted(counts)
                and empty[0]<=empty[1]==empty[2] and normalized[0]==normalized[1]==normalized[2],
                'CONTINUITY_TAIL')
        out.append(dict(query=counts[0],prepared=counts[1],final=counts[2],no_forward=empty))
    return out


def qsa_reads(r,old,identity,paths,*,shared=False):
    from .qsa_producer_review import classify_reads,production
    from .replica_projection_review import check_axis
    axis=r['replica_axis']
    limit=identity['capacity']
    engine=identity['replica']['engine']
    prior=old['replica_axis'] if old else {}
    steps=r['steps']
    kept=axis['steps']
    require(type(steps) is int and steps>=0 and steps==r['events'].get('steps',0)
            and not r['open_step'] and not r['recovery_required'],'CONTINUITY_STEPS')
    if not axis['omitted']:
        keys,_=check_axis(r,engine,paths,shared,prior,capacity=limit)
    else:
        require(not shared,'SHARED_AXIS_DETAIL_MISSING')
        require(steps>96 and len(kept)==96 and type(axis['omitted']) is int
                and axis['omitted']==steps-len(kept) and axis['engine']==engine
                and kept[:len(prior.get('steps',()))]==prior.get('steps',[])
                and all(type(axis[k]) is int and axis[k]>=prior.get(k,0)
                        for k in ('dummy','no_forward','omitted')),'CONTINUITY_PREFIX')
        keys=set()
        slots={}
        for t in kept:
            n=len(t['counts'])
            require(0<n<=limit and n==len(t['requests'])==len(t['slots'])==len(set(t['slots']))
                    and len(set(t['requests']))==n and 'shared_fields' not in t,'CONTINUITY_MEMBERS')
            for name,slot,count in zip(t['requests'],t['slots'],t['counts'],strict=True):
                require(type(name) is str and len(name)==64 and all(x in '0123456789abcdef' for x in name)
                        and type(slot) is int and 0<=slot<limit and type(count) is int and count>0
                        and slots.setdefault(name,slot)==slot,'CONTINUITY_SAMPLE')
                keys.add(name)
    require(steps>=(old or {}).get('steps',0),'CONTINUITY_ORDER')
    changed=set()
    if steps:
        proof=production(r,paths,shared,capacity=limit)
        routes=classify_reads(r,paths,shared,(old or {}).get('reader_routes',{}))
        changed={p for p in paths if r['changed_rows'][p]}
        retained_valid=sum(sum(x['counts']) for x in kept)
        require(all(r['physical_reads'][p]==steps and
                    r['valid_rows'][p]>=retained_valid+axis['omitted'] for p in paths),
                'CONTINUITY_READ_ROWS')
        proof=dict(readers=proof['reads'],hits=proof['hits'],routes=routes)
    else:
        proof=dict(readers=0,hits=0,routes={})
    return keys,changed,dict(**proof,engine=engine,omitted=axis['omitted'],
                             sampled_widths=sorted({len(x['counts']) for x in kept}))


def work(rows):
    total=0
    for x in rows:
        usage=x['response']['usage']
        cached=usage['prompt_tokens_details']['cached_tokens']
        prompt=usage['prompt_tokens']
        decoded=usage['completion_tokens']
        require(type(prompt) is int and type(cached) is int and 0<=cached<prompt and
                type(decoded) is int and decoded==len(x['tokens'])>0,'CONTINUITY_USAGE')
        total+=prompt-cached+decoded-1
    return total


def check_expert_delta(proof, axis, expected, wave):
    # Source counts belong to the engines, not the expert destinations.
    # Preserve engine order before comparing with the whole HTTP wave.
    rows = proof['source_tokens']
    require(rows == [item['local_valid'] for item in axis] and
            all(type(n) is int and n >= 0 for n in rows) and sum(rows) == expected and
            [d['hits'] for d in proof['delta']] == wave['hits'] and
            [d['readers'] for d in proof['delta']] == wave['images'], 'CONTINUITY_EXPERT_DELTA')


def consumption(result,doc,label,contract,dispatch,sites,owners,identities,*,layout=None):
    from fault_injection.b3.environment import fingerprint
    from .replica_projection_review import engine_rows,check_routing
    expert=layout is not None
    registry=result['program']=='dcatpfi-registry'
    require(contract['mode']=='saturation' and contract['name']=='b3.row9.quant_saturation'
            and [x['rank'] for x in identities]==list(owners.members)==[x['rank'] for x in sites]
            and all(len(group)==1 for group in owners.tp) and len(owners.tp)==2,'CONTINUITY_SCOPE')
    opened=doc(label+'-open')
    if expert:
        from .saturation_expert_review import analyze
        epoch=fingerprint([opened['active_key']['key'],opened['evidence']['operation'],layout.identity])
    else:
        paths={r[k] for r in dispatch['readers'] for k in ('qkv','index')}
        require(len(paths)==2*len(dispatch['geometry']['layers'])>0,'CONTINUITY_READERS')
    prior=None
    records=[]
    requests=expected=0
    for i,wave in enumerate(result['waves']):
        rows=doc(label+'-wave-'+str(i))
        requests+=len(rows)
        expected+=work(rows)
        values=[item['value'] for item in doc(label+'-query-'+str(i))['ranks']]
        reports=[value['report'] for value in values]
        for site,r in zip(sites,reports,strict=True):
            require(r['ticket']==site['ticket'] and 'numeric_sample' not in r
                    and not r['open_step'] and not r['recovery_required'],'CONTINUITY_TICKET')
        axis=cases.saturation_progress(reports,expert=expert)
        require(sum(item['local_valid'] for item in axis)==expected,'CONTINUITY_EFFECTIVE_ROWS')
        if expert:
            proof=analyze(reports,owners=owners,layout=layout,epoch=epoch,paths=dispatch['paths'],
                          previous=prior,k=dispatch['k'])
            check_expert_delta(proof,axis,expected,wave)
            wave['observed']=proof
            covered=proof['change_on_all_paths']
        else:
            keys=[];observed=[];covered=True
            for index,(r,identity) in enumerate(zip(reports,identities,strict=True)):
                domain,changed,seen=qsa_reads(r,prior[index] if prior else None,identity,paths)
                keys.append(domain)
                observed.append(seen)
                covered=covered and (changed==paths)
            axes=[r['replica_axis'] for r in reports]
            distinct=engine_rows(owners,keys,axes)
            if not any(entry['omitted'] for entry in axes):
                check_routing(distinct,requests)
            else:
                require(sum(map(len,distinct))<=requests,'CONTINUITY_SAMPLE_COUNT')
            require(all(v.get('request_count_source')=='api_completed_since_enable'
                        and type(v.get('request_count')) is int and v['request_count']==requests
                        for v in values),'CONTINUITY_REQUESTS')
            wave['observed']=observed
        wave.update(effective_rows=expected,progress=axis,requested=len(rows))
        records.append(dict(progress=axis,hits=[r['attempts']['hits'] for r in reports],
                            readers=[r['readers'] for r in reports]))
        prior=reports
    proof=cases.saturation_proof(reports,records,expert=expert,registry=registry)
    require(proof==doc(label+'-continuity'),'CONTINUITY_CROSSCHECK')
    result.update(target_filter=dispatch['filter'],continuity=proof,change_on_all_paths=covered,
                  detail_scope='retained prefix only',effective_rows=expected,requested=requests,
                  same_instance_combined=False)
    result['readers']=result.pop('images')
    return result
