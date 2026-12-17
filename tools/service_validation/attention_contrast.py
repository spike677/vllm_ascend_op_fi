"""Paired read-only attention contrasts. Counts are row pairs, not independent trials."""
from itertools import combinations

from attention_evidence import compare, decode_rows, same_input_controls, span, check


def summarize(receipt,model):
    check(model in ('q4','v41') and receipt['device']['result']=='FINISHED'
          and receipt['release']['removed'] and receipt['release']['exit']==0
          and receipt['guard_ended'] and receipt['no_process_after']==[2,5]
          and receipt['device']['image']==receipt['check']['image']
          and not receipt['qualification_granted'], 'SURVEY_RELEASE')
    data=receipt['attention']
    check(data['injections']==0 and not data['qualified'] and not data['actual_partition_proven']
          and not data['reduction_proven'] and data['protocol']=='attention-survey-v1','SURVEY_SCOPE')
    samples=data['samples']
    check([s['length'] for s in samples]==[91,512,514,4096]*2 and
          [s['case'] for s in samples]==list(range(8)),'SURVEY_LENGTHS')
    sites={c['site'] for c in samples[0]['steps']['0']}
    for s in samples:
        check(set(s['steps'])=={'0','1'},'SURVEY_GROUP')
        for r,calls in s['steps'].items():
            span(calls,s['length'],sites,model=='v41')
            check(all(c['rank']==int(r) and c['tp']==[0,1] and not c['qualified'] for c in calls),
                  'SURVEY_OWNER')
        check(s['prompt_sha256']==samples[s['case']%4]['prompt_sha256'],'SURVEY_REPEAT')
    pairs=compare(samples)
    check(pairs==data['pairs'] and same_input_controls(samples,pairs)==data['controls']
          and decode_rows(samples)==data['decode'],'SURVEY_PAIRING')
    index={(p['rank'],p['site'],p['position'],p['first'],p['second']):p for p in pairs}
    check(len(pairs)==len(index),'SURVEY_DUPLICATE')
    blocks=[]
    for i,j in combinations(range(4),2):
        for rank,site,pos in sorted({k[:3] for k in index if k[3:]==(i,j)}):
            def get(a,b):
                return index[rank,site,pos,min(a,b),max(a,b)]
            on_shape=[get(i,i+4),get(j,j+4)]
            cross=[get(a,b) for a in (i,i+4) for b in (j,j+4)]
            stable=all(p['same_operands'] and not (p['shape_change'] or p['path_change'] or
                       p['output_change']) for p in on_shape)
            equal=all(p['shape_change'] and p['same_operands'] for p in cross)
            blocks.append(dict(rank=rank,site=site,position=pos,
                               lengths=[samples[i]['length'],samples[j]['length']],
                               stable=stable,equal=equal,comparable=stable and equal and
                               not any(p['path_change'] for p in cross),
                               path_change=any(p['path_change'] for p in cross),
                               mismatches=sorted({k for p in cross for k in p['mismatch']}),
                               output_deltas=sum(p['output_change'] for p in cross)))
    check(4*len(blocks)==sum(p['shape_change'] for p in pairs),'SURVEY_REPETITIONS')
    return dict(model=model,wheel=receipt['build']['sha256'],archive=receipt['archive'],
                image=receipt['device']['image'],model_identity=receipt['model'],sites=sorted(sites),
                decode_rows=len(data['decode']),paired_rows=len(pairs),
                within_shape=sum(not p['shape_change'] for p in pairs),
                cross_shape=4*len(blocks),stable_equal=sum(b['comparable'] for b in blocks),
                stable_equal_with_output_change=sum(b['comparable'] and b['output_deltas']>0
                                                    for b in blocks),
                calls_per_rank={r:sum(len(s['steps'][r]) for s in samples) for r in ('0','1')},
                repeated_tokens_equal=[s['tokens']==samples[i+4]['tokens'] for i,s in enumerate(samples[:4])],
                contrasts=blocks,actual_partition_proven=False,reduction_order_proven=False,
                qualification_granted=False,trial=False,cleanup_warning=receipt['cleanup_warning'])
