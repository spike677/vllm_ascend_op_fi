"""Offline review of a native reload rehearsal. Never confers a fault grant."""
from collections import Counter
from hashlib import sha256
import json


def check(value, why):
    if not value:
        raise ValueError('REHEARSAL_'+why)


def canonical(value):
    return sha256(json.dumps(value,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def device_extent(name, value):
    import math
    units=value['storage_units']
    size=value['element_bytes']
    backing=value['backing_bytes']
    logical=math.prod(value['shape'])
    check(all(type(z) is int and z>0 for z in (size,units,backing,logical)), 'EXTENT')
    packed=(name.endswith(('.experts.w13_weight','.experts.w2_weight')) and
            value['format']==29 and value['dtype']=='torch.int32')
    check(value['packed_nz_int32'] is packed, 'PACKING')
    if packed:
        check(size==4 and len(value['shape'])==3 and units in (logical,logical*4)
              and value['nbytes']==backing==4*logical,'PACKED_BYTES')
    else:
        check(logical*size<=value['nbytes']==units*size<=backing, 'STORAGE')


def expert_fields(root, fact, entries):
    """Independently reconstruct the expected representation from slot geometry.

    A retained FP32 table, a private list and a list of views have distinct
    evidence. Do not accept an alias in place of a physical table.
    """
    from fault_injection.b3.service_expert_domain import verify_sizes
    sizes=verify_sizes(fact)
    form=fact['storage_form']
    check(form in ('stacked','listed','mega_views'),'W8_FORM')
    n,h,m=fact['slots'],fact['hidden'],fact['intermediate']
    prefix=root+'.'
    check(root.endswith('.experts') and root.split('.')[0].isdigit(), 'W8_LAYER')
    present={k[len(prefix):] for k in entries if k.startswith(prefix)}
    physical=set()
    sidecars=set()

    def strides(shape):
        result=[]
        size=1
        for d in reversed(shape):
            result.append(size)
            size*=d
        return list(reversed(result)),size

    def table(name,shape,kind,unit,*,flat=False,aliases=False):
        listed=form=='listed'
        for i in range(n if listed else 1):
            label=name+'_list.'+str(i) if listed else name
            key=prefix+label
            dims=shape if listed else [n*shape[0]] if flat else [n]+shape
            stride,count=strides(dims)
            value=entries.get(key,{})
            check(value.get('shape')==dims and value.get('stride')==stride
                  and value.get('dtype')==kind and value.get('nbytes')==count*unit
                  and value.get('offset')==0 and not {'alias','view','empty_bias'}.intersection(value),
                  'W8_TABLE_'+label)
            physical.add(label)
        if aliases and form=='mega_views':
            view_stride,step=strides(shape)
            for i in range(n):
                key=prefix+'cann_mega_moe_'+name+'_list.'+str(i)
                expected=dict(view=prefix+name,slot=i,offset=i*step,shape=shape,stride=view_stride,dtype=kind)
                check(canonical(entries.get(key))==canonical(expected),'W8_VIEW')
                sidecars.add(key)

    for role,short,k,c in (('w13','w1',h,2*m),('w2','w2',m,h)):
        row=fact['operands'][role]
        table(role+'_weight',[k,c],'torch.int8',1,aliases=True)
        if form!='listed' or role=='w2':
            table(role+'_weight_scale',[c],'torch.bfloat16',2)
        if row['fp32']:
            table(role+'_weight_scale_fp32',[c],'torch.float32',4)
        if row['fused']:
            table('fused_'+short+'_scale',[c],'torch.int64',8,flat=True,aliases=True)
        marker=prefix+'fused_'+short+'_scale_bias.0'
        if marker in entries:
            check(row['fused'] and canonical(entries[marker])==canonical(dict(empty_bias=True)),
                  'W8_BIAS_MARKER')
            sidecars.add(marker)
    extra=present-physical-{k[len(prefix):] for k in sidecars}
    check(extra<={'ascend_expert_map','w13_weight_offset','w2_weight_offset'}
          and all('alias' not in entries[prefix+k] for k in extra),'W8_UNDECLARED')
    check(len(physical)==sizes['weight_objects']+sizes['scale_objects'] and
          sum(entries[prefix+k]['nbytes'] for k in physical)==sizes['weight_bytes']+sizes['scale_bytes'],
          'W8_PHYSICAL')
    return sidecars


def field_integrity(entries, *, sidecars=()):
    check(entries, 'EMPTY')
    for name, value in entries.items():
        if name in sidecars:
            continue
        check('view' not in value and 'empty_bias' not in value,'UNKNOWN_VIEW')
        if 'alias' in value:
            check(set(value)=={'alias'} and value['alias'] in entries and value['alias'] not in sidecars and 'alias' not in entries[value['alias']],
                  'UNOWNED_ALIAS')
        else:
            if str(value.get('device','')).startswith('npu:'):
                device_extent(name,value)
            check(type(value['nbytes']) is int and value['nbytes']>0 and value['offset']==0
                  and len(bytes.fromhex(value['sha256']))==32 and value['dtype']
                  and len(value['shape'])==len(value['stride']),'TENSOR')
    return sum(v.get('nbytes',0) for v in entries.values())


def expected_slots(plan, records):
    expected={(layer,f['role']) for f in plan['families'] for layer in f['layers']}
    check(len(expected)==len(records) and {(p['layer'],p['role']) for p in records}==expected,
          'DECLARED_ROLES')
    return {f'{i}.{role}' for i,role in expected}


def compare(before,after,expected):
    """Addresses may change. A change in storage sharing must not go unnoticed."""
    for record in (before,after):
        check(record['declared']==record['referenced']==len(expected)
              and not record['missing'] and not record['rejected']
              and set(record['methods'])==expected and record['entries_sha256']==canonical(record['entries']),
              'INCOMPLETE_REFERENCE')
        layouts=record.get('expert_layouts',{})
        check(not layouts or set(layouts)=={r for r in expected if r.endswith('.experts')},
              'W8_DECLARATIONS')
        sidecars=set()
        for key,info in layouts.items():
            sidecars.update(expert_fields(key,info,record['entries']))
        check(record['read_bytes']==field_integrity(record['entries'],sidecars=sidecars),'BYTE_COUNT')
        names={key: set() for key in expected}
        for name in record['entries']:
            layer,role,part=name.split('.',2)
            names[layer+'.'+role].add(part.split('.')[0])
        for key,fields in names.items():
            if key in layouts:
                continue
            if key.endswith('.experts'):
                check(all(({w+'_weight',w+'_weight_list'} & fields) and w+'_weight_scale' in fields
                          for w in ('w13','w2')),'EXPERT_COMPANIONS')
            else:
                check({'weight','weight_scale'}<=fields,'WEIGHT_OR_SCALE')
    check(before['binding']!=after['binding'],'STALE')
    check(canonical(before.get('expert_layouts'))==canonical(after.get('expert_layouts')),'W8_LAYOUT_CHANGE')
    check(all(after[k]==before[k] for k in ('manifest','methods','modules','selection')),'ROLE_DRIFT')
    check(set(before['entries'])==set(after['entries']),'OBJECT_SET')
    changes=[k for k,v in before['entries'].items() if after['entries'][k]!=v]
    return dict(changes=changes,matched=not changes,keys=len(before['entries']),
                byte_count=before['read_bytes'],sha256=before['entries_sha256'],
                physical=sum('nbytes' in v for v in before['entries'].values()),
                quantities=dict(Counter(k.split('.',2)[-1].split('.')[0] for k in before['entries'])))


def verified_configuration(probe, declaration):
    """Reconstruct the checkpoint→runtime comparison independently from the adapter."""
    original=declaration['geometry']
    expected=dict(original)
    expected['layer_types']=[
        'indexed_attention' if label=='full_attention' else label for label in original['layer_types']]
    check(probe['text_type']=='qwen4_exp_text' and probe['config']==declaration['metadata']['config.json']
          and canonical(probe['geometry'])==canonical(expected), 'CONFIGURATION')
    return [n for n,label in enumerate(expected['layer_types']) if label=='indexed_attention']


def source_attestation(symbols, files):
    bindings={}
    for role in ('worker','runner','loader_method','model'):
        entry=symbols[role]
        filename=entry['module'].replace('.','/')+'.py'
        check(filename in files and entry['sha256']==files[filename]['sha256'],'SOURCE_'+role)
        bindings[role]=filename
    return bindings


def verify_flow(calls):
    expected=['pause_generation','collective_rpc','collective_rpc','reset_prefix_cache',
              'reset_encoder_cache','collective_rpc','resume_scheduler']
    significant=[]
    last=-1
    paused=False
    for event in calls:
        name=event['method']
        check(event['elapsed']>=0 and last<=event['start'],'CLOCK')
        last=event['start']+event['elapsed']
        if name in ('is_scheduler_paused','has_work','is_running'):
            wants={'is_scheduler_paused':paused,'has_work':False,'is_running':True}
            check(event['value'] is wants[name],'ENGINE')
            continue
        significant.append(name)
        if name in ('pause_generation','resume_scheduler'):
            paused=name=='pause_generation'
        if name!='collective_rpc':
            check(event['value'] is (True if name=='reset_prefix_cache' else None),'CONTROL_RESULT')
    check(significant==expected,'OPERATION_COUNT')
    return [e['elapsed'] for e in calls if e['method']=='collective_rpc']


def report(read,plan_bytes,expected_software):
    """read returns the exact file bytes from one job archive, without extraction."""
    raw={}
    def doc(path):
        data=read(path+'.json')
        raw[path]=sha256(data).hexdigest()
        return json.loads(data)
    plan=json.loads(plan_bytes)
    manifest=sha256(plan_bytes).hexdigest()
    control=doc('check/rehearsal')
    state=doc('device/state')
    check(not plan['executable'] and control['manifest']==manifest and control['devices_used'] is False
          and state['phase']=='FINISHED' and state['devices_used'] is True and not state['qualification_granted'],
          'STATE')
    layers=verified_configuration(control,plan['models']['q4'])
    p=doc('check/precheck')
    (start,)=doc('device/startup')
    front=start['frontend']
    run=front['run']
    check(front['api_count']==1 and front['engines']==[0] and front['profile']=='q4'
          and start['tp_groups']=={'0':[0,1]} and start['plugin'] is False
          and start['members']==[0,1] and not start['calls_observed'] and not start['bindings']
          and p['argv']==doc('device/starting')['argv'] and not p['plugin']
          and p['software']['sha256']==expected_software,'SERVICE')
    names={x['name'] for x in plan['contracts']}
    ranks=start['identity']
    check([v['rank'] for v in ranks]==[0,1] and len({v['boot'] for v in ranks})==2,'GROUP')
    for phase in ('initial','pre-reference','post-reference','ending'):
        status=doc('device/'+phase)
        check(status['exit_code']==0 and status['service']==run and status['active_key'] is None
              and status['identity']==ranks and [x['rank'] for x in status['ranks']]==[0,1]
              and all(x['ok'] and x['value']['owner'] is None and
                      x['value']['report']==dict(idle=True,pins=0) for x in status['ranks']),'IDLE')
    proof=doc('device/reload')
    check(proof['exit_code']==0 and proof['rehearsal'] and not proof['qualification_granted'],'RELOAD')
    ev=proof['evidence']
    check(ev['service']==run and ev['native_returns']==[None,None] and len(ev['audits'])==6,'PROTOCOL')
    for phase in ('begin','drain','checked','end'):
        item=ev[phase]['0']
        check(item['query']['operation']==ev['operation'] and item['run']==run and item['boot']==start['api_boot']
              and item['accepted']==item['complete']==ev['begin']['0']['accepted']>0
              and item['unfinished']==item['inflight']==0 and not item['failed'],'TRAFFIC')
    timing=verify_flow(ev['calls'])
    check(len(ev['native'])==len(ranks)==2 and control['context']['module']=='vllm.config.vllm'
          and control['context']['name']=='set_current_vllm_config','CONTEXT')
    parts=[]
    for i,rank in enumerate(ranks):
        native=ev['native'][i]
        check(native['result'] is None and native['synchronized'] is native['context_restored'] is True
              and native['context']==control['context'] and native['prior'] in ('empty','own')
              and native['run']==run and native['operation']==ev['operation'] and native['rank']==i
              and native['boot']==rank['boot'],'CONTEXT_RETURN')
        site=start['sites'][i]
        inventory=site['projection_inventory']
        check(rank['tp']==[0,1] and rank['profile']=='q4-tp2' and rank['software']['sha256']==expected_software
              and rank['prefix'] and rank['eager'] and rank['async_scheduling'] and rank['capacity']==8
              and not rank['plugin'] and site['rank']==i and site['boot']==rank['boot']
              and set(site['sites'])==names and all('permit' not in v for v in site['sites'].values())
              and inventory['manifest']==manifest and not inventory['executable'],'RANK')
        keys=expected_slots(plan['models']['q4'],inventory['records'])
        for stage in ('before','after'):
            both=ev[stage]
            r=both[i]
            check(len(both)==2 and r['rank']==i and r['run']==run and r['phase']==stage and
                  r['boot']==rank['boot'] and r['operation']==ev['operation'] and r['synchronized'] and
                  not r['writes_by_tester'] and r['slots']['manifest']==manifest and
                  r['slots']['selection']==inventory['selection'] and r['source']==ev['before'][0]['source'],
                  'WITNESS')
        before,after=ev['before'][i],ev['after'][i]
        check(before['slots']['binding']==inventory['binding'],'STARTUP_BINDING')
        for n,rows in enumerate(ev['audits']):
            r=rows[i]
            check(len(rows)==2 and r['rank']==i and r['boot']==rank['boot'] and r['ok']
                  and r['binding'] is None and r['trace'] is None and r['synchronized'] is True
                  and r['report']==dict(idle=True,pins=0) and r['encoder']['request_inputs']==0 and
                  (n<3 or r['encoder']['caches']==dict(encoder_outputs=0)), 'ASYNC_READERS')
        part=compare(before['slots'],after['slots'],keys)
        check(part['matched'],'BYTE_DRIFT')
        parts.append(dict(part,rank=i,boot=rank['boot'],peak_allocated=after['peak'],
                          allocated=[before['allocated'],after['allocated']]))
    (first,)=doc('device/before-reference')
    (second,)=doc('device/after-reference')
    check(first['input_sha256']==second['input_sha256'] and first['index']==second['index']
          and len(first['tokens'])==len(second['tokens'])==4, 'SAMPLE')
    release=doc('device/release')
    check(release['exit']==0 and release['removed'] and release['completed']==1,'RELEASE')
    return dict(indexed_layers=layers,service=run,software=expected_software,manifest=manifest,model=state['model'],image=state['image'],
                ranks=parts,source=ev['before'][0]['source'],native=ev['native'],observation_s=[timing[0],timing[2]],reload_s=timing[1],
                same_tokens=first['tokens']==second['tokens'],same_text=first['text']==second['text'],
                no_fault=True,raw=raw,qualification_granted=False,damaged_weight_recovery_proven=False)

def replacement_identity(startup, initial):
    """Read the verified API/DP2 roster and idle receipts, without sending RPCs."""
    import re
    from dcatpfi_tools.service_replicas import merge_views
    from fault_injection.b3.service_snapshot_ownership import Owners
    census=merge_views(startup)
    api=startup[0]
    rows=api['identity']
    owners=Owners.bind(census,rows)
    check(api.get('dedicated') is True and api['frontend']['api_index']==0
          and initial['service']==owners.service and type(initial['exit_code']) is int
          and initial['exit_code']==0 and initial['active_key'] is None
          and initial['qualification_granted'] is False and type(initial['inflight']) is int
          and initial['inflight']==0 and not initial['sites']
          and canonical(initial['identity'])==canonical(rows),'REPLACEMENT_INITIAL')
    check(len(initial['ranks'])==len(owners.members),'REPLACEMENT_COUNT')
    stable=[]
    for row,r,status in zip(rows,owners.members,initial['ranks'],strict=True):
        idle=dict(frame_count=0,owner=None,recipe={},report=dict(idle=True,pins=0),
                  request_count=0,targets=[],trace=None)
        check(status['ok'] is True and type(status['rank']) is int and status['rank']==r
              and canonical(status['value'])==canonical(idle),'REPLACEMENT_BUSY')
        code=row['software']['sha256']
        check(type(code) is str and re.fullmatch('[0-9a-f]{64}',code)
              and code==rows[0]['software']['sha256'] and row['eager'] is True
              and row['plugin'] is False,'REPLACEMENT_SOFTWARE')
        stable.append(dict(rank=r,replica={k:v for k,v in row['replica'].items() if k!='run'},
                  software=code,worker={k:row[k] for k in ('profile','versions','runtime','hardware',
                      'capacity','prefix','async_scheduling','measure')}))
    check(api['api_boot'] not in owners.boots,'REPLACEMENT_DUPLICATE')
    scope=dict(frontend={k:v for k,v in api['frontend'].items() if k!='run'},
               scheduler=api['scheduler_sources'],workers=stable)
    check(scope['scheduler'],'REPLACEMENT_SCHEDULER')
    return owners,api['api_boot'],canonical(scope)


def replacement_pair(old, new):
    """Necessary conditions only. Different workers do not prove a new EngineCore.

    Inputs are (startup.json, initial.json) pairs. Matching these reports
    never lifts isolation or substitutes for the original loader/field proof.
    """
    a,api_a,scope_a=replacement_identity(*old)
    b,api_b,scope_b=replacement_identity(*new)
    check(a.service!=b.service and not {api_a,*a.boots}.intersection({api_b,*b.boots}),
          'REPLACEMENT_STALE')
    check(scope_a==scope_b,'REPLACEMENT_SCOPE')
    return dict(old=a.service,new=b.service,workers=len(b.members),tp=b.tp,ep=b.ep,
                scope=scope_b,api_workers_changed=True,release_allowed=False,
                recovery_proven=False,qualification_granted=False,
                missing=['authorized_operation','engine_generations','original_loading_source',
                         'fields_and_rebind','cache_isolation','fresh_requests_and_final_audit'])
