"""Verify an archived blue paired text trial using the matching installed product, offline."""
from hashlib import sha256
import io
import json
import tarfile

from . import paired_text as pt, visual_cases as cases
from .archive_protocol import collection_label
from .dedicated_review import require
from .ep_wave_control import aggregate


class Window:
    def __init__(self,payload,checksum):
        from dcatpfi_tools.service_install import installed_files
        from dcatpfi_tools.service_replicas import merge_views
        from fault_injection.b3.service_snapshot_ownership import Owners
        import gzip
        require(sha256(payload).hexdigest()==checksum,'TEXT_ARCHIVE_SHA')
        self.checksum=checksum
        self.tar=tarfile.open(fileobj=io.BytesIO(gzip.decompress(payload)))
        files=[f.name for f in self.tar if f.isfile()]
        require(len(files)==len(set(files)) and all(f.isfile() or f.isdir() for f in self.tar),'TEXT_ARCHIVE')
        for folder,manifest in (('device','files'),('check','files'),('in','inputs')):
            src=folder+'/'+manifest+'.json'
            table=self.read(src)
            if folder!='in':
                require(set(table)=={k.split('/',1)[1] for k in files if k.startswith(folder+'/') and k!=src},
                        'TEXT_INVENTORY')
            require(all(sha256(self.raw(folder+'/'+k)).hexdigest()==digest for k,digest in table.items()),
                    'TEXT_ORIGINAL')
        self.profile=self.read('in/profile.json')
        self.pre=pre=self.read('check/precheck.json')
        self.release=rel=self.doc('release')
        guard=[json.loads(line) for line in self.raw('bounded.jsonl').splitlines()]
        require(guard[0]['phase']=='begin' and guard[-1]['phase']=='guard_ended' and
                0<guard[-1]['time']-guard[0]['time']<=3600 and rel['removed'] is True and rel['exit']==0,
                'TEXT_WINDOW')
        self.state=st=self.doc('state')
        pc=self.read('check/state.json')
        require(st['scan']['status']=='OK' and pc['phase']==st['phase']=='FINISHED'
                and pc['inputs']==st['inputs']==sha256(self.raw('in/inputs.json')).hexdigest()
                and pc['image']==st['image'] and not pc['devices_used'] and st['devices_used']
                and not st['qualification_granted'],'TEXT_TRIAL')
        self.views=views=self.doc('startup')
        view,=views
        self.view=view
        self.owners=owners=Owners.bind(merge_views(views),view['identity'])
        self.done=done=self.doc('completed')
        self.build=build=self.read('in/build.json')
        self.installed=installation=installed_files()['sha256']
        require(view['frontend']['api_count']==1 and len(owners.tp)==2 and all(len(t)==1 for t in owners.tp)
                and done['run']==owners.service and len(done['results'])==rel['completed']
                and not done['plugin'] and not done['qualification_granted']
                and sha256(self.raw('in/'+build['wheel'])).hexdigest()==build['sha256']
                and all(not i['plugin'] and not i['measure'] and i['software']['sha256']==
                        pre['software']['sha256']==installation for i in view['identity']),'TEXT_RUNTIME')
        pt.audit(self.doc('initial'),views)
        pt.audit(self.doc('ending'),views)

    def raw(self,name):
        return self.tar.extractfile(name).read()

    def read(self,name):
        return json.loads(self.raw(name))

    def doc(self,name):
        return self.read('device/'+name+'.json')

    def evidence(self):
        return dict(archive=self.checksum,run=self.owners.service,installed=self.installed,
                    model=self.state['model'],image=self.state['image'],inputs=self.state['inputs'],
                    release=self.release,wheel=self.build['sha256'],software_commit=self.build['commit'],
                    runtime=self.view['identity'][0]['runtime'],tp=self.owners.tp,boots=self.owners.boots,
                    api_count=1,hardware='A2',scope='Qwen4 blue dedicated DP2 TP1 EP2 only',
                    qualification_granted=False,yellow_elf=False)


def _bound_cycle_grant(aliases, plans, text):
    require(set(plans)==set(cases.BOUND_NAMES) and text=='b3.row18.norm_output',
            'DECLARED_BOUND_PLANS')
    return {n:aliases[n] for n in (*cases.BOUND_NAMES,text)}


def declared_scope(read, profile, installation):
    """Use the independently pinned service release for this archived protocol."""
    from fault_injection.b3.service_model_manifest import service
    from dcatpfi_tools import service_dedicated_worker as worker
    from dcatpfi_tools.b3_public_names import service_public_names
    from . import combined_trial, combined_review
    import os
    selected=service(check_request=True)
    require(selected is not None and worker.combined()
            and os.environ.get('DCAT_DEDICATED_DP')=='isolated-q4-2x1'
            and selected.receipt['source']=='external','DECLARED_REPLAY_REQUIRED')
    digest=selected.receipt['digest']
    require(sha256(read('in/q4.model.json')).hexdigest()==digest
            and read('in/model.sha256').decode().strip()==digest
            and json.loads(read('check/model-release.json'))==selected.receipt,'DECLARED_REPLAY_RELEASE')
    pre=json.loads(read('check/precheck.json'))
    require(pre['software']['sha256']==installation and not pre['devices_used']
            and not pre['plugin'] and not pre['trial'],'DECLARED_REPLAY_INSTALL')
    delta=profile['exercise']==cases.QUANT_DELTA
    attention=profile['exercise']==cases.ATTENTION_DELTA
    roles=profile['exercise']==cases.ROLES_DELTA
    tail=profile['exercise']==cases.TAIL_DELTA
    cache_delta=tail or profile['exercise']==cases.CACHE_DELTA
    routes=profile['exercise']==cases.ROUTE_DELTA
    text_delta=attention or cache_delta or routes or roles or profile['exercise']==cases.TEXT_DELTA
    # The installed candidate roster is independent of this window's narrower grant.
    from dcatpfi_tools.service_combined import names as projection_names
    names=projection_names()
    require(names in (cases.BOUND_NAMES+cases.QUANT_NAMES,cases.EXTENDED_NAMES),
            'DECLARED_REPLAY_PROJECTION')
    all_names=worker.scope()
    text='b3.row18.norm_output'
    authorized_text={text,*cases.TEXT_DELTA_NAMES}
    require({n for n in all_names if worker.selected_text(n)}==authorized_text,
            'DECLARED_REPLAY_TEXT_INVENTORY')
    aliases={r['internal_name']:k for k,r in service_public_names(model='q4').items() if r['internal_name'] in all_names}
    from fault_injection.b3.service_catalogue import PATCH_NAMES
    require(all(collection_label(n)=='visual' for n in PATCH_NAMES),'DECLARED_REPLAY_PATCH_INVENTORY')
    attention_names=set(cases.ATTENTION_DELTA_NAMES)
    require(all(collection_label(n)=='q4-dp-attention' for n in attention_names),
            'DECLARED_REPLAY_ATTENTION_INVENTORY')
    local_names=set(cases.ROLES_DELTA_NAMES)
    require(all(collection_label(n)=='q4-dp-roles' for n in local_names),'DECLARED_REPLAY_LOCAL_INVENTORY')
    cache_names=set(cases.CACHE_DELTA_NAMES+cases.TAIL_DELTA_NAMES)
    route_names=set(cases.ROUTE_DELTA_NAMES)
    require(all(collection_label(n)=='q4-dp-cache' for n in cache_names),
            'DECLARED_REPLAY_CACHE_INVENTORY')
    require(all(worker.selected_route(n)=='q4-ep-routes' for n in route_names),
            'DECLARED_REPLAY_ROUTE_INVENTORY')
    require(set(aliases)==set(all_names)=={*names,*authorized_text,*cache_names,*route_names,*local_names,*attention_names,*PATCH_NAMES}
            and pre['variants']=={n:aliases[n] for n in names},'DECLARED_REPLAY_SCOPE')
    specs=combined_trial.contracts(selected.package['contracts'], names, pre['variants'])
    manifest=json.loads(read('check/producer-scope.json'))
    require(manifest==dict(contracts=specs,manifest=digest,filter={},devices_used=False,
                           qualification_granted=False),'DECLARED_REPLAY_OPERATIONS')
    record=json.loads(read('check/bound-waves.json'))
    if profile.get('exercise')==cases.VISUAL_DELTA:
        visual=cases.VISUAL_DELTA_NAMES
        require(profile==dict(model='q4',operation='dedicated-visual',api_count=1,
                              protocol='q4-combined',exercise=cases.VISUAL_DELTA)
                and visual==tuple(PATCH_NAMES) and record=={}
                and json.loads(read('check/bound-visual.json'))==cases.visual_plan(json.loads(read('in/images.json'))),
                'DECLARED_VISUAL_SCOPE')
        return selected.receipt,visual,{n:aliases[n] for n in visual},{},{}
    if routes:
        from . import ep_route_review,ep_wave_review
        captured,contracts=ep_route_review.descriptions()
        text=cases.ROUTE_DELTA_NAMES
        require(all(worker.selected_route(n)=='q4-ep-routes' for n in text)
                and [r['name'] for r in contracts]==list(text)
                and all(r['public']==aliases[r['name']] for r in contracts)
                and record=={} and json.loads(read('check/route-scope.json'))==captured,
                'DECLARED_ROUTE_READERS')
        waves=ep_wave_review.plan(profile,json.loads(read('in/images.json')),json.loads(read('check/route-waves.json')))
        return selected.receipt,text,{n:aliases[n] for n in text},{r['name']:r for r in contracts},{n:waves for n in text}
    if text_delta:
        text=cases.ATTENTION_DELTA_NAMES if attention else cases.ROLES_DELTA_NAMES if roles else cases.TAIL_DELTA_NAMES if tail else cases.CACHE_DELTA_NAMES if cache_delta else cases.TEXT_DELTA_NAMES
        require(profile['protocol']=='q4-combined' and profile['api_count']==1
                and profile['model']=='q4' and record=={}
                and json.loads(read('check/bound-text.json'))=={
                    n:cases.text_hashes(n,length=8 if cache_delta else 4) for n in text},'DECLARED_TEXT_PLAN')
        aliases={n:aliases[n] for n in text}
        plans={}
    else:
        plans=combined_review.bound_plans(profile,json.loads(read('in/images.json')),record)
    if profile['exercise']==cases.BOUND_CYCLES:
        # Discovery validates the complete installed catalogue above. Only
        # the three original producers and norm belong to the eight cycles.
        aliases=_bound_cycle_grant(aliases,plans,text)
    if profile['exercise']==cases.EDGE_DELTA:
        require(names==cases.EXTENDED_NAMES,'DECLARED_REPLAY_EDGE')
        text=None
        aliases={cases.PREDECESSOR_NAME:aliases[cases.PREDECESSOR_NAME]}
    if delta:
        # Discovery covers both cohorts. This grant covers only the new
        # temporary operations. No projection/text from the earlier trial.
        text=None
        aliases={n:aliases[n] for n in cases.QUANT_NAMES}
    return selected.receipt,text,aliases,{x['name']:x for x in specs if x['name'] in plans},plans


def clip_delivery(row,owners):
    """Check every *applicable* position, including zero writes below the edge."""
    changed=set()
    expected={}
    for wave in row['waves']:
        require(len(wave['groups'])==len(owners.tp),'CLIP_GROUPS')
        for engine,(team,g) in enumerate(zip(owners.tp,wave['groups'],strict=True)):
            n=g['clip_eligible']
            sites=g['sites']
            require(type(n) is int and 0<=n<=sum(g['scheduled'])
                    and g['engine']==engine and tuple(g['members'])==team
                    and sites and len(set(sites))==len(sites)
                    and expected.setdefault(engine,sites)==sites
                    and g['reads_by_shard_and_site']==[[n]*len(sites) for _ in team]
                    and g['changed_by_shard']==[n*len(sites)]*len(team)
                    and g['changed_and_read']==bool(n)
                    and (n>0 or not g['boundary_reads']),'CLIP_APPLICABILITY')
            if n:
                changed.update(team)
    require(changed and row['changed_all_workers']==(changed==set(owners.members)),
            'CLIP_WORKER_COVERAGE')
    return sorted(changed)


def clip_pair(cycles,owners):
    entries=[c for c in cycles if c['variant']=='b3.row6.position_clip']
    if entries:
        require([c['program'] for c in entries]==['dcat','dcatpfi-registry']
                and {r for c in entries for r in c['eligible_readers']}==set(owners.members),
                'CLIP_BOTH_ENGINES')


def _visual_cycle(window, grant, variant, public, program, seen):
    from dcatpfi_tools.records import section
    from dcatpfi_tools.service_replicas import merge_views
    from . import paired_images, paired_image_archive, paired_q4

    def commands(binary, selector, verbs):
        return {key:[binary,verb,selector] for key,verb in
                zip(('enable','status','disable'),verbs,strict=True)}

    spec=dict(task='visual',internal=variant,public=public,target_filter={},
              recovery='ONLINE_CHECK_REQUIRED',
              dcat=commands('dcat',public,('inject','query','clean')),
              registry=commands('dcatpfi-registry',section(public),('enable','status','disable')))
    owners=window.owners
    binding=paired_images.bind(window.view,merge_views(window.views),owners,spec,grant)
    record=paired_q4.cycle(window.doc,window.views,grant,variant=variant,public=public,
                           program=program,owners=owners)
    images=window.read('in/images.json')
    bodies=[json.dumps(cases.request(im,4),sort_keys=True).encode() for im in images]
    detail=paired_image_archive.cycle(window.doc,binding,record,bodies,seen,owners)
    delivery=detail['image_delivery']
    require(record['both'] and record['persistent'] and delivery['each_engine_read']
            and delivery.get('each_engine_paired',True)
            and len(record['waves'])==len(delivery['waves'])==len(cases.visual_batches()),
            'DECLARED_VISUAL_READERS')
    record.update(image_delivery=delivery,continued=True,
                  actual_image_reads=sum(sum(w['images']) for w in record['waves']))
    require(record['actual_image_reads']==len(images),'DECLARED_VISUAL_COUNT')
    return record


def review_declared(window):
    """Replay each protocol independently, then reconcile the single service generation."""
    from . import combined_trial, combined_review
    from .paired_scope import wheel_software
    from .paired_q4 import verify_grant
    import zipfile
    from pathlib import Path
    doc,owners,api=window.doc,window.owners,window.view
    release,text,aliases,specs,plans=declared_scope(window.raw,window.profile,window.installed)
    actual=doc('starting')
    with zipfile.ZipFile(io.BytesIO(window.raw('in/'+window.build['wheel']))) as wheel:
        files,software=wheel_software(wheel)
    require(software==window.installed and actual['argv']==window.pre['argv']
            and actual['run']==owners.service and api['scheduler_sources']==window.pre['sources']
            and api['dedicated'] and not api['bindings'] and api['model_release']==release
            and owners.tp==((0,),(1,)) and owners.ep==(0,1) and all(
                x['runtime']['runner']=='v2' and x['profile']=='q4' and x['capacity']==8
                and x['prefix'] and x['eager'] and x['async_scheduling']
                and 'dcatpfi_tools/service_dedicated_worker.py' in x['software']['loaded']
                and all(files[k]==v for k,v in x['software']['loaded'].items())
                for x in api['identity']),'DECLARED_REPLAY_IDENTITY')
    grant=doc('permit-scope')
    verify_grant(grant,None,'DECLARED_REPLAY_PERMIT')
    require(set(grant['targets'])==set(aliases) and
            grant['boots']==dict(zip(map(str,owners.members),owners.boots,strict=True))
            and doc('catalogue-command')==dict(argv=['dcat','list'],exit=0),'DECLARED_REPLAY_MEMBERS')
    selected=doc('combined-scope')
    routes=text==cases.ROUTE_DELTA_NAMES
    require(set(selected)==(set() if routes else set(specs)),'DECLARED_REPLAY_SITES')
    proofs={}
    for name in selected:
        sites=[s['sites'][name] for s in api['sites']]
        proof=combined_trial.selection(sites,owners,api['identity'],name)
        require(proof==selected[name] and proof['manifest']==release['digest'] and
                {str(s['rank']):s['binding'] for s in sites}==grant['targets'][name],
                'DECLARED_REPLAY_DRIFT')
        proofs[name]=(sites,proof)
    done=window.done['results']
    require(len(done)==2*len(aliases),'DECLARED_REPLAY_TOTAL')
    edge=window.profile['exercise']==cases.EDGE_DELTA
    combined_trial.check_order(done,text=text,delta=text is None and not edge,edge=edge)
    if text==cases.CACHE_DELTA_NAMES:
        require(not _cache_discovery(window,text),'DECLARED_CACHE_INCOMPLETE')
    for file in window.read('device/files.json'):
        if file.endswith('-command.json'):
            require(doc(file[:-len('-command.json')]).get('model_release')==release,
                    'DECLARED_REPLAY_COMMAND')
    cycles=[]
    visual_requests=set()
    for i,entry in enumerate(done,1):
        name,program=entry['name'],entry['entry']
        public=aliases[name]
        registry=program=='dcatpfi-registry'
        label=('cfe-' if registry else 'dcat-')+public.split('.')[-1]
        require(doc(label+'-result')==entry and entry['public']==public and
                entry['owner']==doc(label+'-open')['active_key'],'DECLARED_REPLAY_ORDER')
        if text==cases.VISUAL_DELTA_NAMES:
            row=_visual_cycle(window,grant,name,public,program,visual_requests)
        elif routes:
            from .qsa_producer_review import grouped_cycle
            from .paired_routes import commands
            _,args=commands(name,public,program,api=api)
            for action,phase in [('show','show'),('open','open'),('clean','clean'),
                                 *(('query',f'query-{j}') for j in range(len(plans[name]['indices'])))]:
                require(doc(label+'-'+phase+'-command')['argv']==args[action],'DECLARED_ROUTE_ARGUMENT')
            row=grouped_cycle(doc,window.views,grant,specs[name],registry,owners=owners,route_plan=plans[name])
            require(row['persistent'] and row['named_site_consumed'] and row['all_members_observed']
                    and row['paths'] and row['remote_pairs']>0 and entry['selection']=={}
                    and row['paired']['first_consumed_wave'] is not None,'DECLARED_ROUTE_RECEIPT')
            answers=[a for wave in row['waves'] for a in wave['answers']]
            row.update(continued=True,changed=[a['on_first'] is not None for a in answers],
                       restored_equal=[a['off_first'] is None for a in answers])
        elif name==text or isinstance(text,tuple) and name in text:
            row=pt.cycle(doc,window.views,grant,name,public,program,owners)
            pt.audit(doc(label+'-paired-base-idle'),window.views)
            answers=[a for wave in row['waves'] for a in wave['answers']]
            require(len(answers)==sum(map(len,cases.text_waves(name))) and row['triggered']
                    and row['continued'],'DECLARED_TEXT_DELIVERY')
            if name=='b3.row6.position_clip':
                row['eligible_readers']=clip_delivery(row,owners)
            else:
                require(row['changed_all_workers'],'DECLARED_TEXT_DELIVERY')
            row.update(variant=name,program=program,states_restored=row['state_restored'],
                       changed=[a['on_first'] is not None for a in answers],
                       restored_equal=[a['off_first'] is None for a in answers])
        else:
            sites,proof=proofs[name]
            row=combined_review.cycle(doc,window.views,grant,specs[name],registry,owners,
                                      sites,proof,plans[name])
        require(row['generation']==i and row['states_restored'],'DECLARED_REPLAY_RESTORE')
        cycles.append(row)
    clip_pair(cycles,owners)
    require(len({op for r in cycles for op in r['operation']})==2*len(cycles),'DECLARED_REPLAY_GENERATION')
    modules=(pt,combined_trial,combined_review)
    extra={}
    if routes:
        from . import ep_route_contrast, ep_route_review, ep_wave_review
        modules+=(ep_route_contrast,ep_route_review,ep_wave_review)
        extra['selector_contrast']=[ep_route_contrast.first_layer_pair(
            doc,[c for c in cycles if c['program']==program],owners.members)
            for program in ('dcat','dcatpfi-registry')]
    return dict(window.evidence(),model_release=release,cycles=cycles,**extra,
                protocol='model.1',reviewer={m.__name__:sha256(Path(m.__file__).read_bytes()).hexdigest()
                                            for m in modules})


def _cache_discovery(window,selected=None):
    """Verify the unarmed decode before allowing the GDN-only refresh."""
    from fault_injection.b3.service_cache_replica import NAMES, after_decode, unavailable
    warm,=window.doc('warmup')
    body=json.dumps(cases.text_request(6,length=8),sort_keys=True).encode()
    require(warm['index']==6 and sha256(body).hexdigest()==warm['input_sha256'] and
            cases.choice(warm['response'],8)==(warm['tokens'],warm['text'],warm['reasoning']),
            'CACHE_WARMUP')
    pt.audit(window.doc('cache-warmup-idle'),window.views)
    samples=window.doc('cache-decode')
    require([s['index'] for s in samples]==list(range(7)),'CACHE_DECODE')
    for i,s in enumerate(samples):
        payload=json.dumps(cases.text_request(i,length=8),sort_keys=True).encode()
        require(sha256(payload).hexdigest()==s['input_sha256'] and
                cases.choice(s['response'],8)==(s['tokens'],s['text'],s['reasoning']),'CACHE_DECODE_BODY')
    pt.audit(window.doc('cache-decode-idle'),window.views)
    options={}
    if selected is not None:
        require(window.doc('cache-discovery-command')==dict(argv=['dcat','list'],exit=0),
                'CACHE_DISCOVERY_COMMAND')
        options['names']=selected
    fresh=after_decode(window.view,window.doc('cache-discovery'),**options)
    blocked=unavailable(fresh,**options)
    selection=window.doc('cache-scope')
    require(selection['blocked']==blocked and selection['available']==[n for n in (selected or NAMES) if n not in blocked],
            'CACHE_DECODE_SCOPE')
    window.views=[fresh]
    return blocked


def review(window):
    from fault_injection.b3.service_text_replica import NAMES
    permit=window.doc('permit-scope')
    names=window.pre['variants']
    if window.profile['protocol']=='q4-dp-roles':
        from fault_injection.b3.service_local_roles import NAMES
    if window.profile['protocol']=='q4-dp-attention':
        from fault_injection.b3.service_attention_replica import NAMES
    blocked={}
    if window.profile['protocol']=='q4-dp-cache':
        from fault_injection.b3.service_cache_replica import NAMES
        blocked=_cache_discovery(window)
    selected=set(NAMES)-set(blocked)
    if 'exercise' in window.profile:
        require(cases.norm_only_profile(window.profile),'TEXT_EXERCISE')
        selected=set(cases.direct_targets(window.profile['protocol'],NAMES,window.profile['exercise']))
    require(set(names)==set(NAMES) and set(permit['targets'])==selected and permit['targets'] and 'text_control' not in window.profile
            and window.profile['protocol'] in ('q4-dp-text','q4-dp-cache','q4-dp-roles','q4-dp-attention'),'TEXT_NAMES')
    rows=[]
    all_ids=set()
    todo={(name,entry) for name in permit['targets'] for entry in ('dcat','dcatpfi-registry')}
    for item in window.done['results']:
        name,entry=item['name'],item['entry']
        require((name,entry) in todo and item['audit'] is True and item['public']==names[name],'TEXT_RESULT')
        todo.remove((name,entry))
        x=pt.cycle(window.doc,window.views,permit,name,names[name],entry,window.owners)
        label=('dcat-' if entry=='dcat' else 'cfe-')+names[name].split('.')[-1]
        require(window.doc(label+'-result')==item and x['generation']==len(rows)+1 and
                item['owner']==window.doc(label+'-open')['active_key'],'TEXT_SEQUENCE')
        pt.audit(window.doc(label+'-paired-base-idle'),window.views)
        ids=x['requests']['response_ids']
        require(all_ids.isdisjoint(ids),'TEXT_SHARED_RESPONSE')
        all_ids.update(ids)
        rows.append(x)
    require(not todo,'TEXT_MISSING')
    return dict(window.evidence(),rows=rows,**({'blocked':blocked} if blocked else {}),triggered=sum(x['triggered'] for x in rows),
                effects=aggregate([p for x in rows for w in x['waves'] for p in w['answers']]),
                attribution='common free prefixes only, no per-request writer attribution')

def controls_for(row,passes):
    """Keep unmatched cache lengths for diagnostics, never use them as paired evidence."""
    from .ep_wave_control import locate
    require(len(passes)==3 and len(row['cached'])==3 and len(set(row['cached']))==1
            and pt.natural(row['cached'][0]),'CONTROL_BASE_CACHE')
    keep=[]
    for i,item in enumerate(passes):
        require(item['image']==row['index'] and item['request']==row['input_sha256']
                and item['prompt']==row['prompt_sha256'] and pt.natural(item['cached']),
                'CONTROL_PROMPT')
        if item['cached']==row['cached'][0]:
            keep.append(i)
    result=locate(row,[passes[i] for i in keep])
    result.update(pass_numbers=keep,cached=[x['cached'] for x in passes],
                  cache_excluded=[dict(phase=i,tokens=x['tokens']) for i,x in enumerate(passes) if i not in keep])
    result['matching_passes']=[[keep[i] for i in group] for group in result['matching_passes']]
    return result


def reference(window,control):
    """Compare the same position in the same submitted wave. No equivalence of scheduling implied."""
    result=review(window)
    other=control.evidence()
    require(all(result[k]==other[k] for k in ('installed','runtime','tp','model','image','wheel','api_count'))
            and control.profile==dict(window.profile,text_control='no-grant.1')
            and window.pre==control.pre and window.owners.service!=control.owners.service
            and window.view['api_boot']!=control.view['api_boot']
            and not set(window.owners.boots).intersection(control.owners.boots)
            and len(control.done['results'])==len(result['rows']),'TEXT_CONTROL_IDENTITY')
    labels=control.read('device/files.json')
    require('permit-scope.json' not in labels and not any(k.startswith(('dcat-','cfe-','catalogue','exit-isolated',
            'exit-hold')) for k in labels) and all(e['candidate_only'] is True and
            e['reason']=='DP2_READ_ONLY' and 'permit' not in e for r in control.view['sites']
            for e in r['sites'].values()),'TEXT_CONTROL_PERMIT')
    pt.audit(control.doc('pre-traffic'),control.views)
    total=varied=paired=comparable=full=0
    changes=[]
    seen=set()
    for group,(flag,row) in enumerate(zip(control.done['results'],result['rows'],strict=True)):
        name=row['name']
        require(flag==dict(cycle=group,run=control.owners.service,name=name,
                authorized=False,injections=0,passes=3),'TEXT_CONTROL_ORDER')
        for i,(wave,sample) in enumerate(zip(row['waves'],cases.text_waves(name),strict=True)):
            sets=[]
            for phase in range(3):
                label=f'plain-{group}-{phase}-{i}'
                items=control.doc(label)
                require([v['index'] for v in items]==sample,'TEXT_CONTROL_BATCH')
                responses=[]
                for raw in items:
                    resp=raw['response']
                    pos=raw['index']
                    require(resp['model']==pt.payload(pos,False)['model'] and resp['object']=='chat.completion'
                            and resp['usage']['completion_tokens']==4 and cases.choice(resp,4)==
                            (raw['tokens'],raw['text'],raw['reasoning']) and resp['id'] and resp['id'] not in seen,
                            'TEXT_CONTROL_RESPONSE')
                    seen.add(resp['id'])
                    responses.append(pt.effects.parse_request(resp,pt.payload(pos,False),pos,
                                                        raw['input_sha256'],sorted_body=True))
                pt.audit(control.doc(label+'-idle'),control.views)
                sets.append(responses)
            for j,(on,off) in enumerate(zip(wave['answers'],zip(*sets,strict=True),strict=True)):
                record=controls_for(on,off)
                count=len(record['pass_numbers'])
                paired+=int(count>0)
                full+=int(count==3)
                comparable+=count
                total+=1
                varied+=int(record['distinct']>1)
                on['unarmed']=record
                if on['off_first'] is not None:
                    changes.append(dict(name=name,entry=row['entry'],wave=i,slot=j,request=on['input_sha256'],
                                        divergence=on['off_first'],before=on['tokens'][0],after=on['tokens'][2],
                                        baseline_seen=bool(record['matching_passes'][0]),
                                        restored_seen=bool(record['matching_passes'][2])))
    return dict(result,control=other,paired=paired,fully_paired=full,submitted=total,
                comparable_passes=comparable,excluded_cache=len(seen)-comparable,
                distinct_controls=varied,off_differences=changes,
                control_answers=len(seen),teacher_forced=False,same_scheduler_proven=False,
                control_switches=0,causation_established=False)
