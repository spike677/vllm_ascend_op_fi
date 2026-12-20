"""Bind existing blue command pairs to a specific installed export, offline.

Read the recipes emitted by every Worker. The stored review retains the
verdict on each reader and the original topology. No field verdict is made.
"""
from hashlib import sha256
import json
from pathlib import Path

from fault_injection.b3.service_admission import _unique
from .dedicated_review import check_members, require
from .paired_commands import actions
from .paired_q4 import audit,verify_grant
from .qsa_producer_review import _archive


def _digest(raw):
    return sha256(raw).hexdigest()


def _load(raw):
    return json.loads(raw,object_pairs_hook=_unique)


def _same(a,b):
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)


def _transition(reply,stage,view,binding,operation):
    run,owner,generation,name=binding['key']
    event=reply['evidence']
    stamp=dict(service=run,owner=owner,generation=generation,action=stage)
    require(event['operation']==operation and event['name']==name
            and _same(event['stamp'],stamp) and event['site']==binding['site']
            and reply['outcome']=='applied','BLUE_STAMP')
    rows=event['applied']
    check_members(rows,view['members'],[x['boot'] for x in view['identity']],worker=True)
    for member in rows:
        require(member['operation']==operation and member['stage']=='applied'
                and _same({k:member[k] for k in stamp},stamp) and member['name']==name
                and member['synchronized'] is True,'BLUE_WORKER')
        if stage=='disable':
            require(member['binding'] is None and member['idle_audit'] is True
                    and member['restored'] is member['bytes_verified'] is True
                    and all(type(member[k]) is int and member[k]==0
                            for k in ('bindings','owners','leases','hooks')),'BLUE_UNDO')
    return rows


def _check_report(status,view,active,recipe,previous):
    require(status['service']==view['frontend']['run'] and status['identity']==view['identity']
            and status['active_key']==active and not status.get('status_unknown'),'BLUE_QUERY_ID')
    check_members(status['ranks'],view['members'],[x['boot'] for x in view['identity']])
    counts=[]
    for i,item in enumerate(status['ranks']):
        state=item['value']
        require(_same(state['recipe'],recipe) and state['owner']==active['owner'],'BLUE_RECIPE_DRIFT')
        # The live report is for the aggregated site. Show lists its individual objects.
        target,=state['targets']
        require(target['name']==recipe['scope']==active['site'] and target['failed']==0
                and type(target['applied']) is int and target['applied']>=0,'BLUE_QUERY_SCOPE')
        report=state['report']
        reader=report.get('reader')
        require(not report.get('first_failure') and not report.get('rejected') and
                (reader is None or reader==recipe['consumer']),'BLUE_READER')
        values=dict(report['attempts'],readers=report['readers'])
        require(all(type(v) is int and v>=0 for v in values.values()) and not values['failed'] and
                (not previous or all(v>=previous[i][k] for k,v in values.items())),'BLUE_COUNTERS')
        counts.append(dict(values,reader=reader))
    return counts


def _scope(view,permit,row,shown,enabled,targets,recipe):
    """Link the exact authorized objects to the Worker inventory, separate from hits."""
    name=row['internal']
    site=shown['sites'][name]
    slots=site['discovery']
    require(site['permit']==enabled['permit']==permit['sha256']
            and site['site']==enabled['site']==recipe['scope']
            and _same(slots,enabled['discovery'])
            and set(slots)==set(map(str,view['members']))==set(permit['targets'][name]),
            'BLUE_GRANT_DRIFT')
    result=[]
    for worker,group in zip(view['identity'],targets,strict=True):
        key=str(worker['rank'])
        item=slots[key]
        branch=item['dispatch']
        require(item['witness']==permit['targets'][name][key] and item['site']==site['site']
                and item.get('rank',worker['rank'])==worker['rank']
                and item.get('boot',worker['boot'])==worker['boot']
                and branch.get('filter',{})==row['target_filter'],'BLUE_SELECTION')
        if 'paths' in branch:
            paths=branch['paths']
        elif 'readers' in branch and 'geometry' in branch:
            paths=[route[k] for route in branch['readers'] for k in ('qkv','index') if route.get(k)]
        else:
            paths=[item['site']]
            require(branch.get('consumer',branch.get('reader'))==recipe['consumer'],'BLUE_READER_SCOPE')
        require(len(set(paths))==len(paths)==len(group) and
                set(paths)=={part['name'] for part in group},'BLUE_PHYSICAL_TARGETS')
        result.append(dict(method=item['method'],witness=item['witness'],
                           dispatch={k:branch[k] for k in ('group','operation','path','hot','mode',
                               'parent_fused','fuse_indexer','writers','layout','stage','fused','domain',
                               'partial_scope','selection','manifest') if k in branch},
                           reader_routes=branch.get('readers'),
                           dispatch_sha256=_digest(json.dumps(branch,sort_keys=True).encode()),
                           ownership_sha256=_digest(json.dumps(item['ownership'],sort_keys=True).encode())))
    return result


def cycle(doc,view,row,rec,grant):
    program=rec.get('entry',rec.get('program'))
    name,public=row['internal'],row['public']
    require(program in ('dcat','dcatpfi-registry') and rec['public']==public
            and rec.get('name',rec.get('variant'))==name
            and rec.get('state_restored',rec.get('states_restored')) is True
            and rec['qualification_granted'] is False,'BLUE_PRIOR')
    prefix=('dcat-' if program=='dcat' else 'cfe-')+public.rsplit('.',1)[-1]+'-'
    cmds=row['dcat' if program=='dcat' else 'registry']

    def command(suffix,argv,verb):
        metadata=doc(prefix+suffix+'-command')
        reply=doc(prefix+suffix)
        require(metadata['argv']==argv and type(metadata['exit']) is int and metadata['exit']==0
                and type(reply['exit_code']) is int and reply['exit_code']==0
                and reply['public_name']==public and reply['source_metadata']['internal_name']==name
                and reply['qualification_granted'] is False,'BLUE_COMMAND')
        options=dict(name=public,verb=verb,layers=None,module_glob=None,row=None)
        if verb=='inject':
            options.update(row['target_filter'])
        require(reply['command']==options,'BLUE_SCOPE')
        return reply

    show=command('show',[program,'show',cmds['enable'][2]],'show')
    check_members(show['ranks'],view['members'],[x['boot'] for x in view['identity']])
    run=view['frontend']['run']
    recipe=show['ranks'][0]['value']['recipe']
    targets=[entry['value']['targets'] for entry in show['ranks']]
    require(show['active_key'] is None and show['service']==run and show['identity']==view['identity']
            and all(_same(y['value']['recipe'],recipe) for y in show['ranks'])
            and all(targets) and recipe['name']==name and recipe['semantic_version']
            and recipe['row'] in row['rows'],'BLUE_SHOW')
    opened=command('open',cmds['enable'],'inject')
    active=opened['active_key']
    generation=rec['generation']
    enabled,disabled=rec['operation']
    require(type(generation) is int and generation>0 and active['owner'] and
            _same(active['key'],[run,active['owner'],generation,name]) and active['name']==name
            and enabled!=disabled,'BLUE_LIFECYCLE')
    start=_transition(opened,'enable',view,active,enabled)
    require(all(x['binding']==active['key'] for x in start),'BLUE_INSTALLED')
    methods=_scope(view,grant,row,show,opened['evidence'],targets,recipe)
    waves=[]
    for index in range(len(rec['waves'])):
        status=command('query-'+str(index),cmds['status'],'query')
        waves.append(_check_report(status,view,active,recipe,waves[-1] if waves else None))
    require(waves and any(x['hits'] and x['consumed'] for x in waves[-1]),'BLUE_UNTRIGGERED')
    for key in ('readers','hits'):
        if key in rec:
            require([i[key] for i in waves[-1]]==rec[key],'BLUE_REVIEW_COUNTS')
    cleaned=command('clean',cmds['disable'],'clean')
    require(cleaned['active_key'] is None and cleaned['recovery_proven'] is True,'BLUE_RESTORED')
    drain=[]
    for before,end in zip(waves[-1],_transition(cleaned,'disable',view,active,disabled),strict=True):
        stats=end['final']['attempts']
        delta=stats['attempts']-before['attempts']
        require(delta==stats['skips']-before['skips'] and delta>=0 and not stats['failed']
                and all(stats[k]==before[k] for k in ('consumed','hits')),'BLUE_EXTRA_CALL')
        drain.append(delta)
    result=doc(prefix+'result')
    require(result['audit'] is True and result['owner']==active and result['name']==name
            and result['entry']==program,'BLUE_AUDIT')
    audit(doc(prefix+'final'),[view])
    return dict(program=program,declared_binding=methods,generation=generation,operation=[enabled,disabled],
                source_prefix='device/'+prefix,declared_site=active['site'],
                waves=waves,drain_skips=drain,bytes_verified=True,audit=True,
                targets=[[y['name'] for y in block] for block in targets],recipe=recipe)


def _summary(row,records):
    ready={c['program']:c for c in records}
    require(len(ready)==len(records)==2 and set(ready)=={'dcat','dcatpfi-registry'},'BLUE_ENDPOINTS')
    first,second=records
    recipe=first['recipe']
    require(_same(recipe,second['recipe']) and first['targets']==second['targets']
            and first['declared_binding']==second['declared_binding']
            and first['declared_site']==second['declared_site'],'BLUE_PAIR_DRIFT')
    declare=('primitive_id','semantic_version','mode','gain')
    observed={k:recipe.get(k) for k in declare}
    matches={k:(_same(observed[k],row['operation'][k]) if observed[k] is not None else None)
             for k in declare}
    return dict(public=row['public'],internal=row['internal'],recipe_row=recipe['row'],observed=observed,
                compared_to_export=matches,adapter=recipe.get('adapter_version'),role=recipe['role'],
                scope=recipe['scope'],reader_contract=recipe['consumer'],targets=first['targets'],
                declared_binding=first['declared_binding'],
                restore_contract=recipe['restore'],target_filter=row['target_filter'],
                cycles=[{k:v for k,v in rec.items() if k not in ('targets','recipe','declared_binding')} for rec in records])


def join(source,archive,binding):
    """A bounded, digest-pinned historical check. Extract no files."""
    review=Path(source).read_bytes()
    prior=_load(review)
    raw=Path(archive).read_bytes()
    require(prior['qualification_granted'] is False and prior['archive']==_digest(raw)
            and binding['schema']=='paired-source-join.1' and not binding['actual_84'],'BLUE_ARCHIVE')
    if Path(source).name in binding['prior']:
        require(binding['prior'][Path(source).name]==_digest(review),'BLUE_REVIEW')
    with _archive(raw) as tf:
        require(len(tf.getnames())==len(set(tf.getnames())) and
                all(x.isfile() or x.isdir() for x in tf),'BLUE_TYPES')
        def read(key):
            return tf.extractfile(key).read()
        def doc(tag):
            return _load(read('device/'+tag+'.json'))
        for folder,index in [('device','files.json'),('in','inputs.json')]:
            entries=_load(read(folder+'/'+index))
            require(all(_digest(read(folder+'/'+p))==v for p,v in entries.items()),'BLUE_FILE')
        profile=_load(read('in/profile.json'))
        build=_load(read('in/build.json'))
        task=profile.get('protocol','visual')
        # The older SUM protocol was a single engine with a TP SUM domain.
        export,=[e for e in binding['exports'] if e['task']==('q4-dp-sum' if task=='tp-sum' else task)]
        commands=export['commands']
        literal=export['literal'].encode()
        require(_digest(literal)==export['cfe_sha256'],'BLUE_EXPORT')
        actions(literal,commands)
        require(profile['model']=='q4' and build['sha256']==prior['wheel']==_digest(read('in/'+build['wheel']))
                and doc('state')['phase']=='FINISHED' and doc('state')['devices_used']
                and doc('state')['inputs']==_digest(read('in/inputs.json'))
                and doc('release')['removed'] is True and doc('release')['exit']==0,'BLUE_SOURCE')
        apis=doc('startup')
        view=apis[0]
        front=view['frontend']
        workers=view['identity']
        members=view['members']
        groups=[view['tp_groups'][str(i)] for i in front['engines']]
        require(len(groups)==len(view['tp_groups']) and all(groups) and
                all(type(rank) is int for rank in members) and all(
                    x['ep'] is None or (len(x['ep'])==len(set(x['ep'])) and x['rank'] in x['ep'])
                    for x in workers),'BLUE_MEMBERS')
        require(front['api_count']==len(apis) and {x['frontend']['api_index'] for x in apis}==set(range(len(apis)))
                and all(x['identity']==workers and x['frontend']['run']==front['run']
                        and x['tp_groups']==view['tp_groups'] for x in apis)
                and [rank for tp in groups for rank in tp]==members==[i['rank'] for i in workers]
                and len(set(members))==len({x['boot'] for x in workers})==len(members)
                and all(x['tp']==tp for tp in groups for x in workers if x['rank'] in tp),
                'BLUE_ROSTER')
        (installed,version),={(x['software']['sha256'],x['software']['version']) for x in workers}
        require(prior.get('run',front['run'])==front['run'] and
                prior.get('installed',prior.get('implementation',installed))==installed,'BLUE_INSTALL')
        records=prior.get('rows',prior.get('cycles'))
        require(len(records)==doc('release')['completed']>0,'BLUE_LENGTH')
        grant=doc('permit-scope')
        verify_grant(grant,None,'BLUE_GRANT_BYTES')
        require(grant['boots']=={str(x['rank']):x['boot'] for x in workers}
                and set(grant['targets'])=={x.get('name',x.get('variant')) for x in records},'BLUE_GRANT_RANGE')
        pairs={}
        generations=set()
        operations=set()
        for item in records:
            row,=[r for r in commands if r['public']==item['public']]
            proof=cycle(doc,view,row,item,grant)
            require(not operations.intersection(proof['operation'])
                    and proof['generation'] not in generations,'BLUE_REUSED')
            operations.update(proof['operation'])
            generations.add(proof['generation'])
            pairs.setdefault(row['public'],[]).append(proof)
        return dict(source=Path(source).name,review_sha256=_digest(review),archive=prior['archive'],
                    task=export['task'],protocol=task,software=installed,version=version,wheel=prior['wheel'],
                    same_installation=installed==export['implementation'] and prior['wheel']==binding['wheel'],
                    permit_sha256=grant['sha256'],service=front['run'],api_count=len(apis),tp=groups,ep=[x['ep'] for x in workers],
                    boots=[x['boot'] for x in workers],members=members,files_sha256=_digest(read('device/files.json')),
                    combinations=[_summary(row,pairs[row['public']]) for row in commands if row['public'] in pairs],
                    field_elf_proven=False,qualification_granted=False,actual_84=False)

def supplement(binding_file,archives):
    """Extend only incomplete links and explicitly requested new originals."""
    base=Path(binding_file).read_bytes()
    binding=_load(base)
    require(binding['schema']=='paired-source-join.1' and not binding['qualification_granted'],'BLUE_REFERENCE')
    results={}
    match=set()
    all_keys=set()
    old=set()
    gaps=set()
    for doc in binding['exports']:
        for row in doc['commands']:
            key=(doc['task'],row['public'])
            require(key not in all_keys,'BLUE_DUPLICATE')
            all_keys.add(key)
            for previous in row['historical_only']:
                old.add(key)
                if previous['semantic_version'] is None:
                    gaps.add((*key,previous['archive'],previous['wheel'],previous['source']))
    seen=set()
    pairs=set()
    cycles=0
    for review,archive in archives:
        run=join(review,archive,binding)
        require(run['archive'] not in seen and run['source'] not in results,'BLUE_DUPLICATE')
        seen.add(run['archive'])
        results[run['source']]=run
        for row in run['combinations']:
            key=run['task'],row['public']
            pairs.add(key)
            cycles+=len(row['cycles'])
            if run['same_installation']:
                match.add(key)
            gaps.discard((*key,run['archive'],run['wheel'],run['source']))
    require(not gaps and results and pairs.issubset(all_keys),'BLUE_UNRESOLVED_LINK')
    return dict(schema='paired-original-receipts.1',binding=Path(binding_file).name,
                binding_sha256=_digest(base),wheel=binding['wheel'],runs=results,
                scope='prior_blue_pairs_only',combinations=len(all_keys),
                with_prior=len(old|pairs),reviewed_combinations=len(pairs),reviewed_cycles=cycles,
                current_installation=sorted(match),without_prior=sorted(all_keys-old-pairs),
                actual_84=False,field_elf_proven=False,qualification_granted=False)
