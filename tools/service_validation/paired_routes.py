"""Drive or replay a route exercise against an already authorized, isolated service.

Only the existing CLI and its receipts are used. No grant, discovery RPC,
server lifecycle or retry is implemented here. The caller owns the guarded
window and saves command and request receipts before returning from each call.
"""
from .dedicated_review import require, check_members
from . import paired_q4 as paired


def _waves(name):
    from .visual_cases import cases,previous_samples,ep_shared_samples
    from fault_injection.b3.service_expert_binding import EP_PREVIOUS,EP_SHARED
    if name in EP_PREVIOUS:
        return previous_samples()
    if name in EP_SHARED:
        return ep_shared_samples()
    return cases(False)


def request_bytes(fixtures,*,name=None):
    """Use the deployed alias, keeping the original blue protocol untouched."""
    import base64,hashlib,json
    from .visual_cases import request,previous_request
    from fault_injection.b3.service_expert_binding import EP_PREVIOUS
    require(len(fixtures)==7 and len({x['sha256'] for x in fixtures})==7,'ROUTE_IMAGES')
    bodies=[]
    for image in fixtures:
        raw=base64.b64decode(image['base64'],validate=True)
        require(raw.startswith(b'\x89PNG\r\n\x1a\n') and
                hashlib.sha256(raw).hexdigest()==image['sha256'],'ROUTE_IMAGE_SHA')
        body=previous_request(image,len(bodies)) if name in EP_PREVIOUS else request(image,4)
        payload=dict(body,model=paired.SERVED)
        bodies.append(json.dumps(payload,sort_keys=True).encode())
    return tuple(bodies)


def check_responses(rows,indices,bodies,seen,*,length=4,model=paired.SERVED):
    """A valid API completion is a prerequisite. Consumption is checked separately."""
    from hashlib import sha256
    from .visual_cases import choice
    require([row['index'] for row in rows]==indices,'ROUTE_WAVE')
    for i,row in zip(indices,rows,strict=True):
        data=row['response']
        usage=data['usage']
        uid=data['id']
        require(type(row['index']) is int and 0<=i<len(bodies)
                and row['input_sha256']==sha256(bodies[i]).hexdigest()
                and data['object']=='chat.completion' and data['model']==model
                and type(uid) is str and uid.strip() and uid not in seen
                and type(usage['prompt_tokens']) is int and usage['prompt_tokens']>0
                and type(length) is int and length in (4,8) and usage['completion_tokens']==length
                and usage['total_tokens']==usage['prompt_tokens']+length
                and choice(data,length)==(row['tokens'],row['text'],row['reasoning']),'ROUTE_COMPLETION')
        seen.add(uid)


def shared_waves(name,samples):
    from fault_injection.b3.service_expert_binding import EP_SHARED
    if name not in EP_SHARED:
        return []
    from .visual_cases import shared_references
    return shared_references(lambda *args: None,'',samples,'base')


def shared_result(doc,label,result):
    """Join B/C/D by the first physically shared slot with both changes."""
    from .projection_coverage import shared_effect
    waves=result['waves']
    evidence=None
    for i,w in enumerate(waves):
        owners=w['joint_by_owner']
        require(len(owners)==len(w['hits']) and sum(owners)==w['joint_slots']
                and all(type(n) is int and n>=0 and (not n or hits>0)
                        for n,hits in zip(owners,w['hits'],strict=True)),'PAIRED_JOINT_OWNER')
        if evidence is None and any(owners):
            evidence=dict(wave=i,destination_index=next(j for j,n in enumerate(owners) if n))
    require((evidence['wave'] if evidence else None)==result['first_joint_wave'],'PAIRED_JOINT_DELTA')
    return shared_effect(lambda k:doc(label+'-'+k),waves,result['requests'],
                         shared_slots=dict(first_joint_read=evidence))


def check_requests(doc,label,*,seen=None,name=None,task=None):
    from hashlib import sha256
    from . import paired_images
    samples=paired_images.waves(task,name) if task else _waves(name)
    bodies=request_bytes(doc('route-images'),name=name if not task or task=='q4-combined' else None)
    used=set() if seen is None else seen
    names=['base']+['wave-'+str(n) for n in range(len(samples))]+['restored']
    ids=[]
    for suffix,indices in zip(names,[samples[0],*samples,samples[0]],strict=True):
        rows=doc(label+'-'+suffix)
        check_responses(rows,indices,bodies,used)
        ids.extend(row['response']['id'] for row in rows)
    refs=paired_images.references(name,samples) if task else shared_waves(name,samples)
    for phase in ('base','restored'):
        for i in refs:
            rows=doc(f'{label}-shared-{phase}-{i}')
            check_responses(rows,samples[i],bodies,used)
            ids.extend(row['response']['id'] for row in rows)
    return dict(alias=paired.SERVED,shared_reference_waves=refs,request_sha256=[sha256(v).hexdigest() for v in bodies],
                response_ids=ids)


def routing_paths(api,name):
    """Validate a complete installed route plan before interpreting its receipts."""
    from fault_injection.b3.service_expert_binding import ROUTE_NAMES,FILTER
    if name not in ROUTE_NAMES:
        return ()
    terms=[entry['sites'][name]['dispatch'] for entry in api['sites']]
    if not any('layer_axis' in x for x in terms):
        return ()
    first=terms[0]
    require(len(terms)==len(api['members']) and first.get('layer_axis')=='ep_routes.1' and
            first.get('filter')==FILTER and len(first['paths'])>1 and
            all(t==first for t in terms),'ROUTE_LAYER_SCOPE')
    return tuple(first['paths'])


def route_label(public, program):
    require(program in ('dcat','dcatpfi-registry'),'ROUTE_PROGRAM')
    return ('dcat-' if program=='dcat' else 'cfe-')+public.split('.')[-1]


def commands(name,public,program,*,api=None):
    from dcatpfi_tools.records import section
    from dcatpfi_tools.b3_public_names import service_public_names
    from fault_injection.b3.service_expert_binding import EP_FILTER,ROUTE_NAMES,EP_ALL,FILTER
    target=FILTER if name in EP_ALL or (api is not None and routing_paths(api,name)) else EP_FILTER
    require(name in ROUTE_NAMES+EP_ALL and service_public_names()[public]['internal_name']==name,
            'ROUTE_PUBLIC')
    label=route_label(public,program)
    options=['--module-glob',target['module_glob']]
    if api is not None and 'model_release' in api:
        from dcatpfi_tools import service_dedicated_worker as worker
        require(worker.selected_route(name) and worker.selected_service().receipt==api['model_release']
                and routing_paths(api,name),'ROUTE_DECLARED_AXIS')
        options=[]
    registry=program=='dcatpfi-registry'
    selector=section(public) if registry else public
    return label,dict(show=[program,'show',selector],
            open=[program,'enable' if registry else 'inject',selector,*options],
            query=[program,'status' if registry else 'query',selector],
            clean=[program,'disable' if registry else 'clean',selector])


def verify_listing(reply,api,grant,name,public,*,phase='list',active=None):
    """The catalogue and both CLIs must resolve the same installed role."""
    from fault_injection.b3.service_catalogue import CONTRACTS
    from fault_injection.b3.service_expert_binding import routing_reader,ROUTE_NAMES
    spec=CONTRACTS[name]
    listing=phase=='list'
    require(reply.get('exit_code')==0 and not reply.get('status_unknown')
            and not reply.get('recovery_required'),'ROUTE_UNVERIFIED_COMMAND')
    require(phase in ('list','show','query') and (phase=='query')==(active is not None)
            and reply['service']==api['frontend']['run'] and reply['identity']==api['identity']
            and reply['exit_code']==0 and reply['active_key']==active
            and reply['qualification_granted'] is False and reply['inflight']==0
            and reply['public_name']==(None if listing else public)
            and reply['command']['verb']==phase,'ROUTE_CLI_SCOPE')
    check_members(reply['ranks'],api['members'],[w['boot'] for w in api['identity']])
    if listing:
        require(reply['public_catalogue'][public]['internal_name']==name and
                set(reply['sites'][name]['discovery'])==set(map(str,api['members'])),
                'ROUTE_CATALOGUE')
    for rank,status in zip(api['sites'],reply['ranks'],strict=True):
        r=str(status['rank'])
        binding=rank['sites'][name]
        dispatch=binding['dispatch']
        require(rank['rank']==status['rank'] and grant['boots'][r]==rank['boot']
                and binding['witness']==grant['targets'][name][r],'ROUTE_IDENTITY')
        info=status['value']
        if listing:
            resolved=reply['sites'][name]['discovery'][r]
            require(all(resolved[k]==binding[k] for k in
                    ('rank','site','ticket','witness','method','ownership','dispatch')),
                    'ROUTE_RESOLUTION')
            info=info['recipes'][name]
        if phase!='query':
            require(info['supported'] is True,'ROUTE_UNAVAILABLE')
        recipe=info['recipe']
        require(recipe['name']==name and recipe['role']==spec.role.key
                and recipe['semantic_version']==spec.version
                and recipe['reader_bindings']==dispatch['readers'],'ROUTE_RECIPE')
        if name in ROUTE_NAMES:
            require(recipe['routing_reader']==dispatch['routing_reader']==routing_reader(spec),'ROUTE_RECIPE')
        else:
            readers=dispatch['readers']
            require(paired.stack_scope([api],name) and 'routing_reader' not in recipe
                    and recipe['consumer_role']==spec.role.consumer=='quantized_product'
                    and recipe['consumer']==','.join(sorted(set(readers['w13'])|{readers['w2']})),
                    'PAIRED_STACK_RECIPE')


def check_catalogue(doc,api,permit,name,public):
    require(doc('catalogue-command')==dict(argv=['dcat','list'],exit=0),'ROUTE_LIST_CLI')
    verify_listing(doc('catalogue'),api,permit,name,public)


def replay_entry(doc,api,permit,name,public,program,waves):
    """Verify full invocations independently of the old two-worker harness."""
    label,argv=commands(name,public,program,api=api)
    check_catalogue(doc,api,permit,name,public)
    active=doc(label+'-open')['active_key']
    require(active['key'][0]==api['frontend']['run'] and active['key'][3]==name
            and active['key'][1]==active['owner'] and active['name']==name,'ROUTE_COMMAND_OWNER')
    for suffix in ('show','open',*(f'query-{i}' for i in range(waves)),'clean'):
        key=label+'-'+suffix
        phase=suffix.split('-')[0]
        require(doc(key+'-command')==dict(exit=0,argv=argv[phase]),'ROUTE_COMMAND')
        reply=doc(key)
        if phase in ('query','show'):
            verify_listing(reply,api,permit,name,public,phase=phase,
                           active=active if phase=='query' else None)
        else:
            require(reply['public_name']==public and reply['exit_code']==0
                    and reply['command']['verb']==('inject' if phase=='open' else 'clean')
                    and reply['command']['name']==public and reply['command']['layers'] is None
                    and reply['command']['module_glob']==(argv['open'][-1] if phase=='open' and '--module-glob' in argv['open'] else None)
                    and reply['active_key']==(active if phase=='open' else None),'ROUTE_REPLY')
    return dict(label=label,argv=argv,queries=waves,verified_members=api['members'])


def check_active(status,api,active,*,visual=False,combined=False,plan=None):
    """Tie a last read to the exact active key before invoking compare-and-clean."""
    require(status.get('exit_code')==0 and not status.get('status_unknown')
            and not status.get('recovery_required')
            and status.get('service')==api['frontend']['run'] and status.get('identity')==api['identity']
            and status.get('active_key')==active and status.get('inflight')==0,
            'ROUTE_ISOLATION_REQUIRED')
    check_members(status['ranks'],api['members'],[w['boot'] for w in api['identity']])
    for item in status['ranks']:
        value=item['value']
        report=value['report']
        if combined:
            from .paired_combined import active_report
            active_report(report,active,item['rank'],closing=True,plan=plan)
        elif visual:
            # Visual.forward uses the same thread as the reader. Its report
            # has no deferred queue. Never ignore an explicit unsafe flag.
            require('visual' in report and report.get('open_step',False) is False and
                    report.get('recovery_required',False) is False,'PAIRED_VISUAL_BUSY')
        else:
            require(report['open_step'] is False and report['recovery_required'] is False,
                    'ROUTE_OWNER_UNPROVEN')
        require(value['owner']==active['owner'] and report['idle'] is False and
                type(report['pins']) is int and report['pins']>0,'ROUTE_OWNER_UNPROVEN')


def _entry(io,*,run,installed,expected,variant,public,program):
    """One manual entry in a guarded test. Calls only the supplied trial transport.

    The caller has already launched, verified the isolated scope, registered
    the permit, issued list and warmed up. No entry point here issues a grant
    or creates a second control channel. A missing command reply is terminal.
    """
    import time
    from fault_injection.b3.service_snapshot_ownership import Owners
    from .dedicated_review import switch
    doc=io.doc
    apis=doc('startup')
    census=paired.startup(apis,run=run,installed=installed,expected=expected)
    members=Owners.bind(census,apis[0]['identity'])
    permit=doc('permit-scope')
    from . import paired_images
    case=getattr(io,'image_binding',None)
    if case is None:
        paired.check_route_permit(apis,census,variant,permit,wire=paired.grant_bytes(doc))
        label,argv=commands(variant,public,program,api=apis[0])
        check_catalogue(doc,apis[0],permit,variant,public)
        samples=_waves(variant)
        refs=shared_waves(variant,samples)
    else:
        require(case.row['public']==public and case.row['internal']==variant and case.view==apis[0]
                and case.grant==permit and case.row['task']==io.task,'PAIRED_IMAGE_SCOPE')
        label,argv=case.commands(program)
        require(doc('catalogue-command')==dict(argv=['dcat','list'],exit=0),'PAIRED_IMAGE_LIST')
        case.listing(doc('catalogue'),'list')
        samples=paired_images.waves(io.task,variant)
        refs=paired_images.references(variant,samples)
    require(permit['expires']>time.time(),'ROUTE_PERMIT_EXPIRED')
    require(not io.started(label),'ROUTE_CHECKPOINT_EXISTS')

    from .visual_cases import ENDPOINT
    combined=case if case and case.combined else None
    bodies=request_bytes(doc('route-images'),name=variant if not case or combined else None)
    seen=set()

    def infer(tag,indices):
        io.infer(tag,ENDPOINT,tuple((i,bodies[i]) for i in indices))
        check_responses(doc(tag),indices,bodies,seen)

    def command(phase,action):
        tag=label+'-'+phase
        io.command(tag,argv[action])
        require(doc(tag+'-command')==dict(argv=argv[action],exit=0),'ROUTE_COMMAND')
        return doc(tag)

    def idle(phase):
        tag=label+'-'+phase
        io.idle(tag)
        paired.audit(doc(tag),apis)

    def reference(phase):
        infer(label+'-'+phase,samples[0])
        for i in refs:
            infer(f'{label}-shared-{phase}-{i}',samples[i])

    idle('before')
    shown=command('show','show')
    if case:
        case.listing(shown,'show')
    else:
        verify_listing(shown,apis[0],permit,variant,public,phase='show')
    reference('base')
    idle('after-base')
    # Once issued, the operation is never replayed by this driver.
    opened=command('open','open')
    active=opened['active_key']
    key=active['key']
    require(key[0]==run and key[3]==variant==active['name'] and key[1]==active['owner'],
            'ROUTE_COMMAND_OWNER')
    switch(opened,key,apis,'enable',permit)
    first_error=None
    try:
        for i,indices in enumerate(samples):
            infer(label+'-wave-'+str(i),indices)
            reply=command('query-'+str(i),'query')
            if case:
                case.listing(reply,'query',active)
            else:
                verify_listing(reply,apis[0],permit,variant,public,phase='query',active=active)
            for row in reply['ranks']:
                r=row['value']['report']
                if combined:
                    from .paired_combined import active_report
                    active_report(r,active,row['rank'],plan=combined.plan)
                    continue
                if case is None:
                    require(not r['pending_join'],'ROUTE_REPORT_FAILED')
                elif case.visual:
                    require('visual' in r and not r['missing'],'PAIRED_VISUAL_CONSUMER')
                else:
                    require(r['open_step'] is False,'PAIRED_QSA_PENDING')
                require(not (r['first_failure'] or r['rejected'] or r['attempts']['failed']
                             or r.get('pending_join') or (r.get('recovery_required',False)
                             if case and case.visual else r['recovery_required'])),'ROUTE_REPORT_FAILED')
    except BaseException as exc:
        first_error=exc
        raise
    finally:
        try:
            io.status(label+'-before-clean')
            check_active(doc(label+'-before-clean'),apis[0],active,visual=bool(case and case.visual),
                         combined=bool(combined),plan=combined.plan if combined else None)
            result=command('clean','clean')
            switch(result,key,apis,'disable',permit)
            idle('idle')
        except BaseException as cleanup:
            if first_error is not None:
                raise first_error from cleanup
            raise
    reference('restored')
    idle('final')
    result=paired.cycle(doc,apis,permit,variant=variant,program=program,public=public,
                        owners=members,weight_layers=case.layers if case else None,combined=combined)
    if case:
        case.replay(doc,program,result,members)
    return result


def execute_entry(io,**settings):
    """Any failure stops this executor. Retain the first exception across isolation."""
    try:
        return _entry(io,**settings)
    except BaseException as error:
        try:
            io.isolate()
        except BaseException as isolation:
            raise error from isolation
        raise
