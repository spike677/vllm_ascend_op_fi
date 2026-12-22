"""Retain the original first-answer score alongside manual visible-answer labels."""
from collections import Counter
import json
from hashlib import sha256

from tools.service_validation.effect_questions import QUESTIONS,answers


def read(path):
    return json.loads(path.read_bytes())


CODES=dict(C='correct',F='format_correct',W='explicit_error',N='no_answer',
           U='unclear',R='self_corrected',B='retracted_correct')


def tally(path,markers):
    proof=read(path/'verified.json')
    assert sha256((path/'evidence.tar.gz').read_bytes()).hexdigest()==proof['archive_sha256']
    rows=[]
    for run in proof['runs']:
        if run['name']!='effect.output_degrade':
            continue
        folder=path/'captured/device'/(run['client']+'-'+run['name'])
        for mode in ('greedy','random'):
            tags=markers[run['client']+'-'+mode].split()
            assert len(tags)==len(QUESTIONS)
            for i,(topic,prompt,wanted) in enumerate(QUESTIONS):
                stats={}
                for s in ('baseline','active','after'):
                    data=read(folder/f'{s}-{mode}-{i}.json')
                    choice,=data['response']['choices']
                    raw=choice['text']
                    assert data['payload']['prompt']==prompt and run[mode][s]['texts'][i]==raw
                    first=run[mode]['accuracy'][s]['per_question'][i]
                    assert first==answers([raw]*len(QUESTIONS))[i]
                    if s=='active':
                        tag=tags[i]
                    else:
                        # All references were inspected before labelling.
                        assert first['first'] and (first['correct'] or (i==5 and first['first']=='Venice'))
                        tag='C' if first['correct'] else 'W'
                    stats[s]=dict(first=first['first'],first_correct=first['correct'],label=CODES[tag],
                        correct=tag in 'CFR',decidable=tag in 'CFWRB',text=raw,
                        finish=choice['finish_reason'],tokens=len(choice['token_ids']))
                rows.append(dict(client=run['client'],mode=mode,index=i,topic=topic,
                                 prompt=prompt,expected=wanted,**stats))
    result={}
    for mode in ('greedy','random','both'):
        selected=[r for r in rows if mode=='both' or r['mode']==mode]
        stages={}
        for s in ('baseline','active','after'):
            totals=Counter(r[s]['label'] for r in selected)
            stages[s]=dict(n=len(selected),labels=totals,finish=Counter(r[s]['finish'] for r in selected),
                           correct=sum(r[s]['correct'] for r in selected),
                           decidable=sum(r[s]['decidable'] for r in selected),
                           explicit_loss=sum(r['baseline']['correct'] and r[s]['decidable']
                                             and not r[s]['correct'] for r in selected),
                           unresolved_after_correct=sum(r['baseline']['correct'] and not r[s]['decidable']
                                                        for r in selected),
                           gain=sum(not r['baseline']['correct'] and r[s]['correct'] for r in selected))
        result[mode]=stages
    return dict(archive=proof['archive_sha256'],labels=CODES,markers=markers,stats=result,rows=rows)
