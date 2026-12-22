"""Recheck the paired long-form experiment without executing generated text."""
from collections import Counter
from hashlib import sha256
import json
from itertools import groupby

from dcatpfi_tools.effect_distribution import require
from .effect_long import NAME, LEVELS, MODES, STAGES, SHORT, TASKS, QUESTIONS, payload
from .effect_questions import answers
from .effect_receipts import cycle


def read(path):
    return json.loads(path.read_bytes())


def grade(code):
    # Parse only return arithmetic on one variable. The model never supplies
    # executable test code. Reject any extra syntax and limit complexity.
    import ast
    import re
    text=code.strip()
    fence=re.fullmatch(r'```(?:python|py)?\s*(.*?)\s*```',text,re.S)
    if fence:
        text=fence[1]
    if len(text)>1024:
        return 'not_checked'
    def value(node,x,depth=0):
        if depth>6:
            raise ValueError()
        if isinstance(node,ast.Constant) and type(node.value) is int and abs(node.value)<100:
            return node.value
        if isinstance(node,ast.Name) and node.id=='x':
            return x
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Mult,ast.Add,ast.Sub)):
            a=value(node.left,x,depth+1)
            b=value(node.right,x,depth+1)
            return a*b if isinstance(node.op,ast.Mult) else a+b if isinstance(node.op,ast.Add) else a-b
        raise ValueError()
    try:
        f,=ast.parse(text).body
        if not isinstance(f,ast.FunctionDef) or f.name!='triple_plus_one' or f.decorator_list or f.returns:
            return 'not_checked'
        if ast.dump(f.args)!=ast.dump(ast.parse('def f(x): pass').body[0].args):
            return 'not_checked'
        r,=f.body
        if not isinstance(r,ast.Return):
            return 'not_checked'
        results=[value(r.value,x) for x in (-17,-1,0,1,2,57)]
    except (SyntaxError,ValueError,TypeError,RecursionError,OverflowError):
        return 'not_checked'
    return '6_of_6' if results==[-50,-2,1,4,7,172] else 'incorrect'


def assess(record,spec,mode,i,begin,end,keys):
    require(record['payload']==payload(spec,'acceptance',mode,i) and record['requested_dp']==i%2
            and begin<=record['start']<=record['end']<=end,'PAIR_IDENTITY')
    reply=record['response']
    item,=reply['choices']
    ids=item['token_ids']
    require(reply['id'] not in keys and isinstance(ids,list) and
            len(ids)==reply['usage']['completion_tokens']<=record['payload']['max_tokens']
            and all(type(k) is int and k>=0 for k in ids),'RESPONSE')
    keys.add(reply['id'])
    txt=item['text']
    finish=item['finish_reason']
    require(finish in ('length','stop'),'TERMINATION')
    code=grade(txt) if i==7 else None
    first=answers([txt]*len(QUESTIONS))[SHORT[i]] if i<len(SHORT) else None
    return dict(id=reply['id'],tokens=len(ids),token_hash=sha256(json.dumps(ids).encode()).hexdigest(),
                text=txt,finish=finish,stop=item.get('stop_reason'),first=first,
                replacement=txt.count('\ufffd'),code=code,
                adjacent=sum(a==b for a,b in zip(ids,ids[1:])),
                longest=max((len(list(v)) for _,v in groupby(ids)),default=0))


def review(d,logs,keys,boots,generations,receipts):
    spec=read(d/'matrix.json')
    require(spec==read(d.parent/'check/matrix.json') and len(spec['prompts'])==8
            and spec['short_indices']==list(SHORT) and spec['prompts'][:4]==[QUESTIONS[k][1] for k in SHORT]
            and all(text in spec['prompts'][i] for i,(_,text) in enumerate(TASKS,4)),
            'PROMPTS')
    recs=list(receipts(logs))
    reports=[]
    previous=0
    for level in LEVELS:
        directory=d/level
        registry=level=='medium'
        require(read(directory/'client.json')==dict(default=dict(model='acceptance',port=19749),
                effects={NAME:dict(level=level)}),'LEVEL_SETTINGS')
        sent=[]
        times=[]
        for step,op in [('01-on','inject'),('02-active','query'),('04-off','clean'),
                        ('05-readback','query'),('06-confirm','query')]:
            stored=read(directory/(step+'.json'))
            result=json.loads(stored['out'])
            status=stored['exit'],result['confirmation']
            alias={'inject':'enable','clean':'disable','query':'status'}[op]
            argv=['dcatpfi-registry',alias,NAME] if registry else ['dcat',op+' '+NAME]
            require(status in ((3,'first_group_only'),(0,'all_groups')) and stored['argv']==argv
                    and result['effect']==NAME and result['level']==level
                    and (op!='query' or result['same_operation']),'CONTROL')
            sent.append(result)
            times.append(stored['at'])
        generation=sent[0]['generation']
        require(times==sorted(times) and generation not in generations,'GENERATION')
        generations.add(generation)
        proof=cycle(sent[:4],logs,((0,),(1,)),'acceptance')
        require(proof==cycle([*sent[:3],sent[-1]],logs,((0,),(1,)),'acceptance')
                and json.loads(json.dumps(proof))==read(directory/'cycle.json')==read(directory/'removed.json'),
                'RECHECK')
        for msg in sent:
            for worker in recs:
                if worker['receipt']==msg['receipt']:
                    require(boots[worker['rank']]==worker['boot'] and worker['ok'],'WORKER')
        require(all(c.get('changed',0)>0 and c.get('unknown_stop_policy',0)==0
                    for c in proof['counters_per_worker'].values()),'HIT')
        rows=[]
        for mode in MODES:
            for i in range(8):
                stages={s:assess(read(directory/f'{s}-{mode}-{i}.json'),spec,mode,i,start,end,keys)
                        for s,(start,end) in zip(STAGES,((previous,times[0]),(times[0],times[1]),
                            (times[3],times[4])),strict=True)}
                rows.append(dict(mode=mode,index=i,dp=i%2,topic=QUESTIONS[SHORT[i]][0] if i<4
                                 else TASKS[i-4][0],**stages))
        previous=times[-1]
        totals={stage:dict(tokens=sum(r[stage]['tokens'] for r in rows),
                   stops=Counter(r[stage]['finish'] for r in rows),
                   first_correct=sum(r[stage]['first']['correct'] for r in rows if r['index']<4),
                   same=sum(r[stage]['token_hash']==r['baseline']['token_hash'] for r in rows),
                   adjacent=sum(r[stage]['adjacent'] for r in rows),
                   replacement=sum(r[stage]['replacement'] for r in rows),
                   code=[r[stage]['code'] for r in rows if r['index']==7]) for stage in STAGES}
        reports.append(dict(name=NAME,level=level,client='registry' if registry else 'dcat',
                        generation=generation,controlled=proof,confirmations=[c['confirmation'] for c in sent],
                        receipts=[c['receipt'] for c in sent],runner=sent[0]['workers'][0]['runner'],
                        end_tokens=sent[0]['workers'][0]['eos_guard'],totals=totals,rows=rows))
    return reports
