"""Verify an archived blue paired text trial using the matching installed product, offline."""
from hashlib import sha256
import io
import json
import tarfile

from . import paired_text as pt, visual_cases as cases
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
        fresh=after_decode(window.view,window.doc('cache-discovery'))
        blocked=unavailable(fresh)
        selection=window.doc('cache-scope')
        require(selection['blocked']==blocked and selection['available']==[n for n in NAMES if n not in blocked],
                'CACHE_DECODE_SCOPE')
        window.views=[fresh]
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
