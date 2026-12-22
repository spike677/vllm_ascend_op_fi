"""Aggregate paired observations; a changed score is not a text judgement."""
from collections import Counter
from itertools import groupby
from pathlib import Path
import json
import re

STAGES=('baseline','active','after')
MODES=('greedy','random')
HAN=re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]')
FRAGMENTS=re.compile(r'[\ufffd\ue000-\uf8ff]|[^\S\r\n]{3,}|[^\w\s]{4,}|_{3,}')
SWITCHES=re.compile(r'(?<=[\u4e00-\u9fff])[A-Za-z]|(?<=[A-Za-z])[\u4e00-\u9fff]')


def load(p):
    return json.loads(p.read_bytes())


def metrics(rows,lexicon):
    ids=[x['token_ids'] for x in rows]
    texts=[x['text'] for x in rows]
    rare=Counter(c for t in texts for c in t if c in lexicon)
    total=sum(map(len,ids))
    pairs=sum(len(w)-1 for w in ids)
    adjacent=sum(a==b for w in ids for a,b in zip(w,w[1:]))
    chars=sum(len(HAN.findall(t)) for t in texts)
    return dict(samples=len(rows),tokens=total,pairs=pairs,adjacent=adjacent,
                adjacent_rate=adjacent/pairs if pairs else None,
                longest_run=max(len(list(g)) for w in ids for _,g in groupby(w)),
                candidate_chars=sum(rare.values()),han=chars,unique_candidates=len(rare),
                candidates_per_100_han=100*sum(rare.values())/chars if chars else None,
                candidate_tokens_in_text=dict(rare),
                with_candidate=sum(any(c in lexicon for c in t) for t in texts),
                with_adjacent=sum(any(a==b for a,b in zip(w,w[1:])) for w in ids),
                with_replacement=sum('\ufffd' in t for t in texts),
                with_script_switch=sum(bool(SWITCHES.search(t)) for t in texts),
                with_fragments=sum(bool(FRAGMENTS.search(t)) for t in texts))


def aggregate(directory, lexicon):
    data=load(directory/'verified.json')
    result={}
    for info in data['runs']:
        name=info['name']
        folder=directory/'captured/device'/(info['client']+'-'+name)
        for mode in MODES:
            part=info[mode]
            for stage in STAGES:
                for i,text in enumerate(part[stage]['texts']):
                    record=load(folder/f'{stage}-{mode}-{i}.json')
                    choice=record['response']['choices'][0]
                    assert choice['text']==text
                    for key in (mode,'both'):
                        result.setdefault((name,key,stage),[]).append(choice)
    return {name:{mode:{s:metrics(result[name,mode,s],lexicon) for s in STAGES}
                  for mode in (*MODES,'both')} for name in sorted({n for n,_,_ in result})}


def paired_accuracy(data):
    result={}
    for mode in (*MODES,'both'):
        total={s:[] for s in STAGES}
        for row in data['runs']:
            if row['name']!='effect.output_degrade':
                continue
            for m in (MODES if mode=='both' else [mode]):
                for stage in STAGES:
                    total[stage].extend(row[m]['accuracy'][stage]['per_question'])
        if not total['baseline']:
            continue
        stats={}
        for s in STAGES:
            pairs=list(zip(total['baseline'],total[s],strict=True))
            assert all((a['prompt'],a['answer'])==(b['prompt'],b['answer']) for a,b in pairs)
            stats[s]=dict(n=len(pairs),correct=sum(b['correct'] for a,b in pairs),
                lost=sum(a['correct'] and not b['correct'] for a,b in pairs),
                gained=sum(not a['correct'] and b['correct'] for a,b in pairs),
                no_first_answer=sum(b['first'] is None for a,b in pairs),
                categories={c:sum(b['correct'] for _,b in pairs if b['category']==c)
                            for c in ('arithmetic','fact','reasoning')})
        result[mode]=stats
    return result
