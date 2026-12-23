"""Independent evidence review after a requested early resource release.

Only the two completed lengths may be scored against post-clean generation.
The interrupted length is never promoted to a cycle, even with two clean replies.
"""
from collections import Counter
from hashlib import sha256
import json
import re

from dcatpfi_tools.effect_distribution import require
from dcatpfi_tools.service_install import installed_files
from .effect_live_review import digest,read,receipts
from .effect_temperature import batch, STAGES, VERSION, plan
from .effect_temperature_review import OPS,check_request,one
from .effect_tp_review import axis_counts


def stopped_wave(d,trial,logs,boots,ids,generations,earliest):
    folder=d/trial['tag']
    require(not any((folder/k).exists() for k in ('cycle.json','removed.json','03-wave.json',
            '05-readback.json','06-confirm.json')) and not list(folder.glob('after-*.json')),'INTERRUPTED')
    times=[]
    commands=[]
    generation=None
    workers=[]
    for step,verb in (OPS[0],OPS[1],OPS[3]):
        raw=read(folder/(step+'.json'))
        doc=json.loads(raw['out'])
        generation=generation or doc['generation']
        incoming=[dict(w) for w in logs if w['receipt']==doc['receipt']]
        require(raw['argv']==['dcat',verb+' '+trial['name']] and raw['exit']==0
                and doc['confirmation']=='all_groups' and doc['level']=='high'
                and doc['effect']==trial['name'] and generation==doc['generation']
                and generation not in generations and len(incoming)==len(doc['workers'])==2,
                'INTERRUPTED_CLIENT')
        for worker in incoming:
            require(worker.pop('model_sha256')==sha256(b'acceptance').hexdigest(),'STOP_ALIAS')
            worker.update(model='acceptance')
            require(worker in doc['workers'] and worker['action']==verb and worker['ok']
                    and worker['generation']==generation and worker['effect']==trial['name']
                    and not worker['pending'] and not worker['sampling_error']
                    and worker['phase']==doc['phase']==('clean' if verb=='clean' else 'active')
                    and worker['attached']==(verb!='clean'),'STOP_CONTROL')
        require({w['rank']:w['boot'] for w in incoming}==boots,'STOP_BOOT')
        times.append(raw['at'])
        workers.append({w['rank']:w for w in incoming})
        commands.append(dict(step=step,at=raw['at'],receipt=doc['receipt'],phase=doc['phase']))
    require(times==sorted(set(times)) and times[-1]<=read(d/'shutdown.json')['at'],'STOP_ORDER')
    waves={}
    records=[]
    for k in (0,1):
        counts=Counter()
        for i,mode in batch(k):
            row=dict(case=trial['cases'][i]['key'],mode=mode,wave=k,topic=trial['cases'][i]['topic'])
            for stage,window in (('baseline',(earliest,times[0])),('active',(times[k],times[k+1]))):
                item=read(folder/f'{stage}-{mode}-{i}.json')
                row[stage]=check_request(item,trial,i,mode,window,ids)
                row['payload']=item['payload']
            counts[mode]+=len(row['active']['token_ids'])
            records.append(row)
        for stage in STAGES[:2]:
            group=[r[stage] for r in records if r['wave']==k]
            require(max(x['start'] for x in group)<min(x['end'] for x in group)
                    and (not k or max(x[stage]['end'] for x in records if not x['wave'])
                         <=min(x['start'] for x in group)),'STOP_WAVE')
        w=axis_counts(workers[k],workers[k+1],counts)
        w['changed_bounds']={mode:[max(0,w['changed']+n-w['logical_rows']),min(n,w['changed'])]
                             for mode,n in counts.items()}
        waves[str(k)]=w
    return dict(tag=trial['tag'],cap=trial['cap'],name=trial['name'],client='dcat',
                generation=generation,records=records,control_steps=commands,waves=waves,
                clean_workers=workers[-1],cycle_complete=False,post_clean_verified=False)


def review_stopped(directory):
    import ast
    d=directory/'captured/device'
    check=directory/'captured/check'
    inputs=directory/'in'
    meta=read(inputs/'manifest.json')
    state=read(d/'state.json')
    require(state['phase']=='FAILED' and state['exit']==130 and state['error']=='TRIAL_FAILED'
            and read(check/'state.json')['phase']=='FINISHED' and
            (d/'trial.log').read_text(encoding='utf8',errors='replace').strip().endswith('KeyboardInterrupt')
            and not (d/'completed.json').exists() and read(d/'shutdown.json')['exit']==0
            and state['release']==dict(removed=True,healthy=True,idle=True,fuser_clear=True),'STOP_STATE')
    for stage in (check,d):
        require(read(stage/'identity.json')['installed']['sha256']==installed_files()['sha256']
                ==meta['install_content_sha256'] and read(stage/'state.json')['inputs']==digest(inputs/'inputs.json')
                and all(digest(stage/k)==v for k,v in read(stage/'files.json').items()),'STOP_FILES')
    require(meta['temperature_pairs']==VERSION and meta['sha256']==digest(inputs/meta['wheel'])
            and all(digest(inputs/k)==digest(directory/'captured/in'/k)==v for k,v in
                    read(inputs/'inputs.json').items()),'STOP_SEAL')
    prompts,=[ast.literal_eval(x.value) for x in ast.parse((inputs/'effects_trial.py').read_bytes()).body
              if isinstance(x,ast.Assign) and any(getattr(t,'id',None)=='PROMPTS' for t in x.targets)]
    spec=plan(prompts)
    require(spec==read(d/'temperature.json')==read(check/'temperature.json'),'STOP_PLAN')
    argv=read(d/'launch.json')['argv']
    require(argv==read(check/'precheck.json')['argv'] and state['network']=='none'
            and all(argv.count(k)==1 and argv[argv.index(k)+1]==v for k,v in {
                '--tensor-parallel-size':'2','--api-server-count':'1','--host':'127.0.0.1',
                '--port':'19749','--worker-extension-cls':'dcatpfi_tools.effect_worker.EffectWorker'}.items())
            and not set(argv)&{'--middleware','--data-parallel-size','--logits-processors'},
            'STOP_LAUNCH')
    lines=re.sub(r'\x1b\[[0-9;]*m','',(d/'server.log').read_text(encoding='utf8',errors='replace')).splitlines()
    logs=list(receipts(lines))
    idle=json.loads(read(d/'00-idle.json')['out'])
    first=[w for w in logs if w['receipt']==idle['receipt']]
    boots={w['rank']:w['boot'] for w in first}
    require(set(boots)=={0,1} and len(first)==len(set(boots.values()))==2 and
            all(w['tp']==w['world']==[0,1] and w['phase']=='idle' for w in first)
            and sum('Injected' in s and meta['extension'] in s for s in lines)==2,'STOP_ROSTER')
    warm=[read(d/f'warmup-{i}.json') for i in range(4)]
    earliest=max(w['end'] for w in warm)
    ids,generations=set(),set()
    runs=[]
    for trial in spec['conditions'][:2]:
        result,earliest=one(d,trial,lines,boots,ids,generations,earliest)
        runs.append(result)
    partial=stopped_wave(d,spec['conditions'][2],logs,boots,ids,generations,earliest)
    require(len(ids)==128 and ids.isdisjoint(w['response']['id'] for w in warm)
            and len(list(d.glob('*/01-on.json')))==3 and len(list(d.glob('*/04-off.json')))==3
            and len(list(d.glob('*/cycle.json')))==2 and not any((d/t['tag']).exists()
                    for t in spec['conditions'][3:]),'STOP_SCOPE')
    return dict(service=directory.name,archive_sha256=digest(directory/'evidence.tar.gz'),
                phase=state['phase'],exit=state['exit'],guard=state['error'],reason='operator_requested_drain',
                inputs=state['inputs'],model=state['model'],image=state['image'],argv=argv,
                wheel=meta['sha256'],installed=meta['install_content_sha256'],boot=boots,runs=runs,
                interrupted=partial,completions=len(ids),release=state['release'],started=state['started'],
                finished=state['finished'],shutdown=read(d/'shutdown.json'),warmup_excluded=len(warm),
                forced_children=any('force killing' in s for s in lines),qualification_granted=False)
