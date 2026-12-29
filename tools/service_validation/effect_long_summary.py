"""Group matched lengths, terminations and explicit human labels. No model executes here."""
from collections import Counter
import hashlib
import json

from .effect_long import SHORT,STAGES,MODES,LEVELS,TASKS
from .effect_metrics import FRAGMENTS


LABELS={'C':'correct','F':'correct_format','S':'self_corrected','W':'wrong',
        'N':'not_answered','U':'unclear','B':'changed_to_wrong'}
GOOD=frozenset('CFS')
BAD=frozenset('WB')


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def details(row,stage,labels):
    r=row[stage]
    text=r['text']
    reason=r['finish']
    if reason=='stop':
        reason='native_stop' if r['stop'] is None else 'requested_stop'
    label=labels[(row['index'],sha(text))]
    assert set(label)=={'answer','readable','relevant','note'}
    assert label['answer'] in LABELS and type(label['readable']) is type(label['relevant']) is bool
    assert isinstance(label['note'],str)
    return dict(**label,text_sha256=sha(text),finish=reason,tokens=r['tokens'],stop=r['stop'],
                matched_before=row['baseline']['token_hash']==r['token_hash'],
                first_correct=r['first']['correct'] if r['first'] is not None else None,
                code=r['code'],adjacent=r['adjacent'],max_run=r['longest'],
                fragments=bool(FRAGMENTS.search(text)),replacement_count=r['replacement'])


def stats(a,stage):
    selected=[r[stage] for r in a]
    def paired(before,now):
        return sum(r['baseline']['answer'] in before and r[stage]['answer'] in now for r in a)
    return dict(n=len(selected),lengths=[r['tokens'] for r in selected],
                total=sum(r['tokens'] for r in selected),finished=Counter(r['finish'] for r in selected),
                truncated=sum(r['finish']=='length' for r in selected),
                became_length=sum(r['baseline']['finish']!='length' and r[stage]['finish']=='length' for r in a),
                stopped_earlier=sum(r[stage]['tokens']<r['baseline']['tokens'] and
                    r[stage]['finish']!='length' for r in a),
                longer=sum(r[stage]['tokens']>r['baseline']['tokens'] for r in a),
                identical=sum(r['matched_before'] for r in selected),
                correct=sum(r['answer'] in GOOD for r in selected),lost=paired(GOOD,BAD),gain=paired(BAD,GOOD),
                ambiguous=paired(GOOD,'NU'),labels=Counter(r['answer'] for r in selected),
                readable=sum(r['readable'] for r in selected),relevant=sum(r['relevant'] for r in selected),
                first=sum(bool(r['first_correct']) for r in selected),
                adjacent=sum(r['adjacent'] for r in selected),
                pairs=sum(max(0,r['tokens']-1) for r in selected),
                max_run=max(r['max_run'] for r in selected),fragmented=sum(r['fragments'] for r in selected),
                with_replacement=sum(bool(r['replacement_count']) for r in selected),
                code=Counter(r['code'] for r in selected if r['code']))


def report(folder,labels):
    data=json.loads((folder/'verified.json').read_bytes())
    assert list(LEVELS)==[run['level'] for run in data['runs']]
    assert data['archive_sha256']==hashlib.sha256((folder/'evidence.tar.gz').read_bytes()).hexdigest()
    expected={(r['index'],sha(r[s]['text'])) for run in data['runs'] for r in run['rows'] for s in STAGES}
    assert expected==set(labels)
    output=[]
    for run in data['runs']:
        raw=run['rows']
        assert len(raw)==16 and {(r['mode'],r['index']) for r in raw}=={
            (m,i) for m in MODES for i in range(len(TASKS)+len(SHORT))}
        rows=[dict(topic=r['topic'],mode=r['mode'],index=r['index'],
                   **{s:details(r,s,labels) for s in STAGES}) for r in raw]
        groups={}
        for mode in (*MODES,'both'):
            cases=[r for r in rows if mode=='both' or mode==r['mode']]
            buckets={'short':[r for r in cases if r['index']<4],
                     'long':[r for r in cases if r['index']>=4], 'all':cases}
            for i,(name,_) in enumerate(TASKS,4):
                buckets[name]=[r for r in cases if r['index']==i]
            groups[mode]={k:{s:stats(v,s) for s in STAGES} for k,v in buckets.items()}
        output.append(dict(level=run['level'],client=run['client'],cases=rows,metrics=groups))
    return dict(archive_sha256=data['archive_sha256'],labels=LABELS,
                human_judgements=True,levels=output)
