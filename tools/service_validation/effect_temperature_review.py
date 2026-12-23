"""Replay paired temperature runs against native TP2 receipts, offline only."""
import ast
from collections import Counter
import json

from dcatpfi_tools.effect_distribution import require
from .effect_live_review import read, digest
from .effect_receipts import cycle
from .effect_temperature import STAGES, VERSION, TEMPERATURES, batch, payload, plan
from .effect_tp_review import GROUPS, axis_counts

OPS=(('01-on','inject'),('02-wave','query'),('03-wave','query'),
     ('04-off','clean'),('05-readback','query'),('06-confirm','query'))


def check_request(item, trial, i, mode, window, ids):
    expected=payload(trial,'acceptance',i,mode)
    require(item['case']==trial['cases'][i]['key'] and item['wave']==i//4
            and item['payload']==expected and 'requested_dp' not in item
            and window[0]<=item['start']<item['end']<=window[1], 'PAIRED_REQUEST')
    reply=item['response']
    require(isinstance(reply['id'],str) and reply['id'] and reply['id'] not in ids
            and len(reply['choices'])==1,'PAIRED_RESPONSE')
    choice=reply['choices'][0]
    ids.add(reply['id'])
    tokens=choice['token_ids']
    finish=choice['finish_reason']
    require(choice['index']==0 and type(choice['text']) is str and
            0<len(tokens)==reply['usage']['completion_tokens']<=trial['cap']
            and all(type(t) is int and t>=0 for t in tokens)
            and (finish=='stop' or finish=='length' and len(tokens)==trial['cap']),
            'PAIRED_OUTPUT')
    return dict(id=reply['id'],text=choice['text'],token_ids=tokens,finish=finish,
                stop_reason=choice.get('stop_reason'),start=item['start'],end=item['end'],
                prompt_tokens=reply['usage']['prompt_tokens'])


def controls(folder, name, lines, boots, generations):
    times=[]
    ops=[]
    for step,verb in OPS:
        item=read(folder/(step+'.json'))
        c=json.loads(item['out'])
        require(item['argv']==['dcat',verb+' '+name] and item['exit']==0 and
                c['effect']==name and c['level']=='high' and c['confirmation']=='all_groups'
                and (verb!='query' or c['same_operation']),'PAIR_DCAT')
        times.append(item['at'])
        ops.append(c)
    require(times==sorted(set(times)) and len(set(c['receipt'] for c in ops))==len(OPS)
            and ops[0]['generation'] not in generations, 'PAIR_GENERATION')
    generations.add(ops[0]['generation'])
    proof=cycle(ops[:5],lines,GROUPS,'acceptance')
    require(proof==cycle([*ops[:4],ops[-1]],lines,GROUPS,'acceptance')
            and all(read(folder/p)==json.loads(json.dumps(proof))
                    for p in ('removed.json','cycle.json')),'PAIR_CLEAN')
    workers=[{w['rank']:w for w in c['workers']} for c in ops]
    head=workers[0][0]
    for group,op in zip(workers,ops,strict=True):
        require({k:w['boot'] for k,w in group.items()}==boots
                and len(op['workers'])==len(boots),'PAIR_WORKER')
        for rank,w in group.items():
            require(w['vocab']>0 and w['eos_guard'] and
                    all(w[k]==head[k] for k in ('runner','vocab','eos_guard','lexicon','rare_candidates')),
                    'PAIR_LEXICON')
            if op['phase']!='active':
                require(not w['pending'] and not w['attached'] and
                        w['counters']==workers[2][rank]['counters']
                        and w['sampling']==workers[2][rank]['sampling'],'PAIR_LATE_ACTIVITY')
    if name=='effect.rare_char':
        require(head['rare_candidates']>0 and len({w['pool']['pool_sha256']
                for w in workers[0].values()})==1,'PAIR_CANDIDATES')
    return times,ops,proof,workers


def one(d, trial, lines, boots, ids, generations, earliest):
    folder=d/trial['tag']
    name=trial['name']
    ts,ops,proof,rows=controls(folder,name,lines,boots,generations)
    pairs={}
    waves={}
    for wave in (0,1):
        limits={'baseline':(earliest,ts[0]),'active':(ts[wave],ts[wave+1]),'after':(ts[4],ts[5])}
        counts=Counter()
        span={}
        for stage in STAGES:
            wave_rows=[]
            for i,mode in batch(wave):
                item=read(folder/f'{stage}-{mode}-{i}.json')
                observed=check_request(item,trial,i,mode,limits[stage],ids)
                if stage=='active':
                    counts[mode]+=len(observed['token_ids'])
                case=trial['cases'][i]
                pair=pairs.setdefault((i,mode),dict(case=case['key'],wave=wave,mode=mode,
                                       topic=case['topic'],payload=item['payload']))
                pair[stage]=observed
                wave_rows.append(observed)
            start=min(o['start'] for o in wave_rows)
            end=max(o['end'] for o in wave_rows)
            require(max(o['start'] for o in wave_rows)<min(o['end'] for o in wave_rows)
                    and (not wave or start>=waves['0']['http'][stage]['end']),'PAIR_WAVES')
            span[stage]=dict(start=start,end=end)
        delta=axis_counts(rows[wave],rows[wave+1],counts)
        require(delta['changed']>0 and delta['mixed_calls']>0,'PAIR_EFFECT')
        # A single counter spans both temperatures. Give sharp marginal bounds,
        # not an invented allocation of changed rows to individual responses.
        delta['changed_bounds']={mode:[max(0,delta['changed']+n-delta['logical_rows']),
                                       min(n,delta['changed'])] for mode,n in counts.items()}
        waves[str(wave)]=dict(**delta,http=span)
    for i in range(len(trial['cases'])):
        require(len({pairs[i,mode][s]['prompt_tokens'] for mode,_ in TEMPERATURES
                     for s in STAGES})==1,'PAIR_PROMPT_SIZE')
    records=list(pairs.values())
    head=rows[0][0]
    result=dict(tag=trial['tag'],cap=trial['cap'],client='dcat',name=name,generation=proof['generation'],
                waves=waves,controlled=proof,rows={k:w['sampling'] for k,w in rows[2].items()},
                control_steps=[dict(step=step,receipt=op['receipt'],phase=op['phase'],
                                    confirmation=op['confirmation'],at=at)
                               for (step,_),op,at in zip(OPS,ops,ts,strict=True)],
                pool=head['rare_candidates'],pool_details=head['pool'],vocabulary=head['vocab'],
                eos_guard=head['eos_guard'],records=records,
                exact_sequences={s:sum(p['baseline']['token_ids']==p[s]['token_ids']
                                       for p in records) for s in STAGES[1:]})
    return result,ts[-1]


def paired_review(directory,meta,lines,boots,ids,generations,earliest):
    d=directory/'captured/device'
    inputs=directory/'in'
    scripts=['effects_trial.py','effect_temperature.py']
    require(meta['temperature_pairs']==VERSION and all(digest(inputs/s)==digest(directory/'captured/in'/s)
            for s in scripts),'PAIR_INPUT')
    module=ast.parse((inputs/scripts[0]).read_bytes())
    assignment,=[x for x in module.body if isinstance(x,ast.Assign) and
                 any(isinstance(t,ast.Name) and t.id=='PROMPTS' for t in x.targets)]
    spec=plan(ast.literal_eval(assignment.value))
    require(spec==read(d/'temperature.json')==read(directory/'captured/check/temperature.json')
            and {x['name'] for x in spec['conditions']}==set(meta['scope']),'PAIR_PLAN')
    runs=[]
    for trial in spec['conditions']:
        run,earliest=one(d,trial,lines,boots,ids,generations,earliest)
        runs.append(run)
    prompts={p['payload']['prompt'] for r in runs for p in r['records']}
    require(len(ids)==288 and len(prompts)==16,'PAIR_COORDINATES')
    return runs,dict(version=VERSION,acceptance_commit=meta['acceptance_commit'],
                     distinct_prompts=len(prompts),distinct_problems=len(spec['conditions'][0]['cases']),
                     pairs=len(ids)//(2*len(STAGES)),controls=len(runs)*len(OPS))
