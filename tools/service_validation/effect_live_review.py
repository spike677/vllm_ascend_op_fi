"""Recheck lab responses, per-engine counters, teardown and packaging identity offline."""
from collections import Counter
import hashlib
from itertools import groupby
import json
import re

from dcatpfi_tools.effect_distribution import NAMES, RARE, require
from dcatpfi_tools.service_install import installed_files
from tools.service_validation.effect_receipts import cycle
from tools.service_validation.effect_questions import QUESTIONS, answers


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def text_observations(records):
    """Descriptive comparisons only. No character statistic certifies garbling."""
    words=[r['token_ids'] for r in records]
    text=[r['text'] for r in records]
    rare=Counter(ch for s in text for ch in s if ch in RARE)
    return dict(samples=len(text),tokens=sum(map(len,words)),chars=sum(map(len,text)),
                pairs=sum(max(len(w)-1,0) for w in words),
                adjacent=sum(a==b for w in words for a,b in zip(w,w[1:])),
                longest_run=max((len(list(g)) for w in words for _,g in groupby(w)),default=0),
                shortlist_chars=sum(rare.values()),shortlist=dict(rare),
                replacement_chars=sum(t.count('\ufffd') for t in text),
                multi_space_runs=sum(len(re.findall(r' {2,}',s)) for s in text),
                underscore_runs=sum(len(re.findall(r'_{2,}',s)) for s in text),
                samples_with_shortlist=sum(any(ch in RARE for ch in t) for t in text),
                samples_with_repeat=sum(any(i==j for i,j in zip(w,w[1:])) for w in words),
                texts=text)


def responses(folder, mode, keys, times):
    stages=('baseline','active','after')
    buckets={s:[] for s in stages}
    graded=folder.name.endswith('effect.output_degrade')
    for i in range(len(QUESTIONS) if graded else 4):
        params=None
        for stage in stages:
            obj=read(folder/f'{stage}-{mode}-{i}.json')
            body=obj['response']
            arg=obj['payload']
            require(arg['temperature']==(0 if mode=='greedy' else 0.85)
                    and arg['model']=='acceptance' and arg['seed']==42+i
                    and arg['return_token_ids'] and obj['requested_dp']==i%2
                    and (params is None or arg==params), 'REQUEST')
            if graded:
                require(arg['prompt']==QUESTIONS[i][1] and arg['max_tokens']==16,'QUESTION')
            lo,hi=times[stage]
            require(lo<=obj['start']<=obj['end']<=hi and body['id'] not in keys,'REQUEST_TIME')
            params=arg
            keys.add(body['id'])
            choice,=body['choices']
            words=choice['token_ids']
            require(words and all(type(w) is int and w>=0 for w in words)
                    and len(words)==body['usage']['completion_tokens'], 'TOKEN_IDS')
            buckets[stage].append(choice)
    comparison={stage:sum(a['token_ids']==b['token_ids']
                for a,b in zip(buckets['baseline'],buckets[stage])) for stage in stages[1:]}
    def first_delta(left,right):
        a,b=left['token_ids'],right['token_ids']
        if a==b:
            return None
        k=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        return {'index':k,'before':a[k] if k<len(a) else None,'after':b[k] if k<len(b) else None}
    def token_digest(row):
        return hashlib.sha256(json.dumps(row['token_ids'],separators=(',',':')).encode()).hexdigest()
    cold=[read(folder.parent/f'warmup-{i}.json') for i in range(4)]
    reference=[]
    if mode=='greedy' and not graded:
        for i,c in enumerate(cold):
            other=read(folder/f'baseline-{mode}-{i}.json')
            require({**c['payload'],'max_tokens':6 if folder.name.endswith('effect.nan') else 48}==other['payload'] and c['end']<=other['start'],
                    'COLD_COMPARISON')
            words=c['response']['choices'][0]['token_ids']
            reference.append(dict(length=len(words),**{s:buckets[s][i]['token_ids'][:len(words)]==words
                                                       for s in ('baseline','after')}))
    accuracy={}
    if graded:
        for s in stages:
            marked=answers([r['text'] for r in buckets[s]])
            accuracy[s]=dict(per_question=marked,correct=sum(r['correct'] for r in marked),
                lost=sum(a['correct'] and not b['correct'] for a,b in zip(
                    accuracy.get('baseline',{}).get('per_question',marked),marked,strict=True)))
    return dict(accuracy=accuracy,exact_sequences_vs_before=comparison,
                token_sha256={s:[token_digest(r) for r in buckets[s]] for s in stages},
                first_after_delta=[first_delta(a,b) for a,b in zip(buckets['baseline'],buckets['after'])],
                cold_prefix_only=reference,**{s:text_observations(buckets[s]) for s in stages})


def receipts(lines):
    for line in lines:
        if 'DCAT_EFFECT_RECEIPT ' in line:
            data,_=json.JSONDecoder().raw_decode(line.split('DCAT_EFFECT_RECEIPT ',1)[1])
            yield data


def verify(folder, name, registry, lines, keys, boots, generations):
    steps=('01-on','02-greedy','03-random','04-off','05-readback','06-confirm')
    verbs=('inject','query','query','clean','query','query')
    controls=[]
    timestamps=[]
    for step,op in zip(steps,verbs):
        sent=read(folder/(step+'.json'))
        action={'inject':'enable','query':'status','clean':'disable'}[op]
        args=(['dcatpfi-registry',action,name] if registry else ['dcat',op+' '+name])
        row=json.loads(sent['out'])
        require(sent['argv']==args and (sent['exit'],row['confirmation']) in (
            (3,'first_group_only'),(0,'all_groups')) and row['effect']==name
            and row['level']=='high' and (op!='query' or row['same_operation']), 'CLI')
        controls.append(row)
        timestamps.append(sent['at'])
    require(timestamps==sorted(timestamps) and controls[0]['generation'] not in generations,
            'GENERATION')
    generations.add(controls[0]['generation'])
    proof=cycle(controls[:5],lines,((0,),(1,)),'acceptance')
    require(proof==cycle([*controls[:4],controls[5]],lines,((0,),(1,)),'acceptance'),
            'POST_QUERY')
    trace=[r for r in receipts(lines) if r.get('generation')==proof['generation']]
    for r in trace:
        require(r['ok'] and boots.setdefault(r['rank'],r['boot'])==r['boot'], 'BOOT')
    prev={}
    changes={}
    usage={}
    earlier={}
    for c in controls[:4]:
        rows={r['rank']:r for r in trace if r['receipt']==c['receipt']}
        require(set(rows)=={0,1},'HIDDEN')
        counts={i:r['counters'].get('changed',0) for i,r in rows.items()}
        changes[c['receipt']]={i:v-prev.get(i,0) for i,v in counts.items()}
        usage[c['receipt']]={i:{k:r['counters'].get(k,0)-earlier.get(i,{}).get(k,0)
                                 for k in ('calls','eligible','changed','changed_scores','skipped')}
                             for i,r in rows.items()}
        earlier={i:r['counters'] for i,r in rows.items()}
        prev=counts
    result={}
    for i,mode in enumerate(('greedy','random'),1):
        delta=changes[controls[i]['receipt']]
        require(all(n>0 for n in delta.values()),'NO_OBSERVED_CHANGE')
        result[mode]=dict(changed_by_engine=delta,counts=usage[controls[i]['receipt']],
                          **responses(folder,mode,keys,{
            'baseline':(0,timestamps[0]),'active':(timestamps[i-1],timestamps[i]),
            'after':(timestamps[4],timestamps[5])}))
    return dict(name=name,client='registry' if registry else 'dcat',generation=proof['generation'],
                confirmations=[c['confirmation'] for c in controls],receipts=[c['receipt'] for c in controls],
                controlled=proof,runner=controls[0]['workers'][0]['runner'],
                candidates=controls[0]['workers'][0]['rare_candidates'],
                pool={r['rank']:r['pool'] for r in trace if r['receipt']==controls[0]['receipt'] and r.get('pool')},
                score_cap=controls[0]['workers'][0]['score_cap'],level=controls[0]['level'],**result)


def evaluate(directory):
    data=directory/'captured'
    d=data/'device'
    meta=read(directory/'in/manifest.json')
    inputs=read(directory/'in/inputs.json')
    require(meta['sha256']==inputs[meta['wheel']]==digest(directory/'in'/meta['wheel'])
            and meta['install_content_sha256']==installed_files()['sha256'],'WHEEL')
    require(all(digest(directory/'in'/p)==h for p,h in inputs.items()),'INPUT')
    for stage in (data/'check',d):
        state=read(stage/'state.json')
        require(state['phase']=='FINISHED' and state['inputs']==digest(directory/'in/inputs.json')
                and state['network']=='none' and state['exit']==0,'STATUS')
        identity=read(stage/'identity.json')
        require(identity['network']==['lo'] and identity['dev']=='1'
                and identity['installed']['sha256']==meta['install_content_sha256'],'INSTALL')
        files=read(stage/'files.json')
        require(all(digest(stage/p)==h for p,h in files.items()),'OUTPUT')
    require(state['release']==dict(healthy=True,idle=True,removed=True,fuser_clear=True)
            and read(d/'completed.json')['healthy'] and read(d/'shutdown.json')['exit'] in (0,-15),
            'RELEASE')
    argv=read(d/'launch.json')['argv']
    if meta.get('lab_layout')=='tp2':
        from tools.service_validation.effect_tp_review import review
        return review(directory,meta,argv,identity,state)
    require(argv==read(data/'check/precheck.json')['argv'] and '--enable-expert-parallel' in argv
            and not set(argv)&{'--middleware','--logits-processors'}
            and all(argv.count(k)==1 and argv[argv.index(k)+1]==v for k,v in {
                '--data-parallel-size':'2','--tensor-parallel-size':'1','--api-server-count':'1',
                '--host':'127.0.0.1','--port':'19749','--worker-extension-cls':meta['extension']
            }.items()),'LAUNCH')
    lines=re.sub(r'\x1b\[[0-9;]*m','',(d/'server.log').read_text(encoding='utf8',errors='replace')).splitlines()
    layout=re.findall(r'rank (\d+) in world size 2 is assigned as DP rank (\d+), PP rank 0, '
                      r'PCP rank 0, TP rank 0, ETP rank 0, EP rank (\d+),','\n'.join(lines))
    require(sorted(layout)==[('0','0','0'),('1','1','1')], 'RANK_ASSIGNMENT')
    require(sum('Injected' in line and meta['extension'] in line for line in lines)==2,'WORKER_EXTENSION')
    idle=json.loads(read(d/'00-idle.json')['out'])
    initial=[r for r in receipts(lines) if r['receipt']==idle['receipt']]
    boots={r['rank']:r['boot'] for r in initial}
    require(len(initial)==len(boots)==len(set(boots.values()))==2
            and all(r['phase']=='idle' and r['ok'] and r['world']==r['dp']==[0,1]
                    and r['rank']==r['engine'] and r['tp']==[r['rank']] for r in initial),'IDLE')
    cold=[read(d/f'warmup-{i}.json') for i in range(4)]
    require(all(c['response']['usage']['completion_tokens']>0 and
                c['end']>=c['start'] for c in cold),'WARMUP')
    forced=any('[shutdown] force killing' in line or 'manager: force killing' in line for line in lines)
    keys,generations=set(),set()
    active=tuple(meta['scope'])
    require(active in (NAMES,('effect.rare_char',),('effect.nan',),('effect.output_degrade',))
            and active==tuple(read(d/'launch.json').get('scope',NAMES)),'SCOPE')
    if active==('effect.nan',):
        require(identity.get('native_nan')=='1','NATIVE_NAN_FLAG')
    if active==('effect.output_degrade',):
        from tools.service_validation.effect_long_review import review
        runs=review(d,lines,keys,boots,generations,receipts)
    else:
        runs=[verify(d/(('registry-' if reg else 'dcat-')+name),name,reg,lines,keys,boots,generations)
              for reg in (False,True) for name in active]
    return dict(service=directory.name,archive_sha256=digest(directory/'evidence.tar.gz'),
                inputs=state['inputs'],model=state['model'],image=state['image'],argv=argv,world_dp_ep=sorted(layout),
                wheel=meta['sha256'],installed=meta['install_content_sha256'],boot=boots,runs=runs,
                completions=len(keys),release=state['release'],started=state['started'],
                shutdown=dict(api_exit=read(d/'shutdown.json')['exit'],forced_children=forced),
                prompts=[c['payload']['prompt'] for c in cold],
                warmup=dict(extra_requests=len(cold),max_seconds=max(c['end']-c['start'] for c in cold)),
                finished=state['finished'],yellow_elf=False,precision_qualified=False)
