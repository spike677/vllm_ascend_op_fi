"""Describe old B8 stimulus differences, never upgrade incomplete originals."""
import argparse,json
from pathlib import Path


def diagnose(root):
    mapping=json.loads((root/'sources.json').read_bytes())['files']
    names=sorted((n for n in mapping if n.startswith('EFFECT-RAW-') and n.endswith('.json')),key=lambda n:int(n.rsplit('cycle',1)[1].split('.')[0]))
    if len(names)!=3:raise ValueError('THREE_ORIGINAL_CYCLES_REQUIRED')
    records=[json.loads((root/mapping[n]['local']).read_bytes()) for n in names]
    schedules=[];comparisons=[]
    for index,record in enumerate(records):
        for w in record['workers']:
            ph={q['phase']:q for q in w['phases']}
            schedules.append(dict(cycle=index,rank=w['rank'],phases={name:[dict(shape=c['tensors'][0]['shape'],requests=c['requests']) for c in ph[name]['hidden_calls']] for name in ('baseline','repeat1','fault')}))
    key=lambda x:(x['logical_request'],x['position'])
    for rank in (0,1):
        a,b=[next(q for w in v['workers'] if w['rank']==rank for q in w['phases'] if q['phase']=='fault') for v in (records[0],records[2])]
        aa={key(x):x for x in a['logits']};bb={key(x):x for x in b['logits']}
        comparisons.append(dict(rank=rank,positions=len(aa),different_fault_logits=sum(aa[k]['statistics']['fault_sha256']!=bb[k]['statistics']['fault_sha256'] for k in aa),different_prefixes=sum(aa[k]['prefix_sha256']!=bb[k]['prefix_sha256'] for k in aa)))
    return dict(status='EVIDENCE_AND_STIMULUS_MISMATCH_RETEST_REQUIRED',qualification_granted=False,
        original_status='NOT_PASSED',originals={n:mapping[n] for n in names},schedules=schedules,cycle0_vs_cycle2=comparisons,
        limitation='Whole hidden hashes cannot reconstruct old request slices. Changed batch partners are a confound, not proof of a numerical kernel cause.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('originals',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=diagnose(a.originals);a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(result['cycle0_vs_cycle2']))
