"""Compare two sealed windows with independent role and clean checks."""
import json
import math
from pathlib import Path
import tarfile
if __package__ == 'replay':
    from service_trial21 import OUTPUT_BUILDS, RANGE_WHEEL
else:
    from ..service_trial21 import OUTPUT_BUILDS, RANGE_WHEEL
from collections import Counter
from .receipts import OUTPUT, check, pack, read, read_archive, sha
from .recovery import check_clean

WIDTHS=(3,1,1,2,3,3)
PHASES=('base','work-0','work-1','work-2','work-3','restored')


def read_case(tag):
    record=closed_artifacts(tag)
    check(record[2]['device']['result']=='FINISHED','RUN')
    return record


def closed_artifacts(tag):
    """Check immutable artifacts only. The caller verifies which phases actually finished."""
    root=Path('.codex-tmp/dcat-blue-1215-service-'+tag)
    d,h,record=read_archive(root)
    def get(k):
        return json.loads(d['device/'+k+'.json'])
    reviewed=read(OUTPUT/(tag+'-review.json'))
    check(record['archive']==reviewed['archive'] and record['guard_ended']
          and get('release')['removed']
          and get('release')['exit']==0 and not record['qualification_granted'],'RUN')
    with tarfile.open(root/'evidence.tar.gz') as tar:
        raw={x.name[7:-4]:json.load(tar.extractfile(x)) for x in tar if x.isfile()
             and x.name.startswith('device/') and x.name.endswith('.raw') and
             x.name.rsplit('/',1)[-1].startswith(('warm-up.','base.','baseline.','restored.','paired-','array-','sequence-'))}
    # qn29's probability-bearing reply failed JSON serialization. Only these
    # sealed Q4 role trials requested tokens without optional probabilities.
    inputs=d['in/inputs.json']
    check(sha(inputs)==record['inputs'],'PAIR_INPUTS')
    protocols={k:'3710096a9cf35b4d213dca095343d65b9fe550e129777464f38e5db1fa93a52e' for k in OUTPUT_BUILDS}
    protocols[RANGE_WHEEL]='d05556af1de0500ed37aa570b12c3dca1678509a05098d662f75a305a31ff30d'
    token_only=(record['build']['sha256'] in protocols and
                json.loads(inputs)['service_probe20.py']==protocols[record['build']['sha256']]
                and all(p['profile']=='q4-tp2' for p in reviewed['profiles']) and bool(reviewed['profiles']))
    def sample(k):
        doc=get(k)
        answers=sorted(raw[k]['choices'],key=lambda c:c['index'])
        check([a['index'] for a in answers]==list(range(len(doc['prompts'])))
              and [a['text'] for a in answers]==doc['text']
              and [a['token_ids'] for a in answers]==doc['tokens']
              and doc['cached']==raw[k]['usage']['prompt_tokens_details']['cached_tokens']==0,
              'SAMPLE_OR_CACHED')
        observed=[]
        for c in answers:
            probs=c['logprobs']
            if token_only:
                check(probs is None and c['finish_reason']=='length' and len(c['token_ids'])==4
                      and all(type(t) is int and 0<=t<248320 for t in c['token_ids']),
                      'INVALID_TOKEN_ONLY')
                observed.append(dict(text=c['text'],tokens=c['token_ids'],
                                     first_token=None,first_top5=None))
                continue
            check(isinstance(probs,dict),'PAIR_SCORE_PROTOCOL')
            check(len(c['token_ids'])==len(probs['token_logprobs'])==len(probs['top_logprobs'])==4
                  and c['finish_reason']=='length' and all(math.isfinite(n) for n in probs['token_logprobs'])
                  and all(math.isfinite(n) for p in probs['top_logprobs'] for n in p.values()),
                  'INVALID_TOP5')
            observed.append(dict(text=c['text'],tokens=c['token_ids'],
                                 first_token=probs['tokens'][0],first_top5=probs['top_logprobs'][0]))
        return dict(label=k,raw_sha256=h['device/'+k+'.raw'],started=doc['started'],ended=doc['ended'],
                    prompt_sha256=sha(pack(doc['prompts'])),answers=observed,cached=doc['cached'])
    return get,sample,record,reviewed,d,h


def diff(a,b):
    check(a['prompt_sha256']==b['prompt_sha256'] and len(a['answers'])==len(b['answers']),'PAIR')
    return [i for i,(x,y) in enumerate(zip(a['answers'],b['answers'],strict=True))
            if x['tokens']!=y['tokens'] or x['text']!=y['text']]


def answer(item,i):
    c=item['answers'][i]
    return (tuple(c['tokens']),c['text'])


def compare_windows(formal, measured, wheel, *, persistent, vocabulary=False):
    if vocabulary:
        if __package__ == 'replay':
            from service_trial21 import VOCAB_WHEEL
        else:
            from ..service_trial21 import VOCAB_WHEEL
        check(wheel==VOCAB_WHEEL and persistent,'VOCAB_RECOVERY_CONTEXT')
    def load(file):
        return read(OUTPUT/file)
    comp=load(formal+'-outputs.json')
    logits=load(formal+'-logits.json')
    joint=load(formal+'-join.json')
    if __package__ == 'replay':
        from service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_BUILDS, OUTPUT_WHEEL, RANGE_WHEEL
    else:
        from ..service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_BUILDS, OUTPUT_WHEEL, RANGE_WHEEL
    if wheel==RANGE_WHEEL:
        from .controls import report
        check(set(joint['variants'])=={'matmul.accumulation_range'} and report(formal)==logits
              and logits['range_proof']['finite_before_and_after'] and logits['range_proof']['rows']>0,
              'RANGE_INTERVAL')
    elif wheel in OUTPUT_BUILDS:
        # +Inf is the explicit target in this ON interval only. Re-derive the
        # signed positions, counts, and both finite OFF segments from raw bytes.
        from .controls import report
        check(set(joint['variants'])=={'projection.nonfinite'} and report(formal)==logits
              and logits['output_proof']['finite_before_and_after'] and
              logits['output_proof']['rows']>0 and logits['nonfinite_tensors'],
              'OUTPUT_NONFINITE_INTERVAL')
    else:
        check(not logits['nonfinite_tensors'],'UNEXPECTED_NONFINITE')
    get,ref,plain,_,_,_=read_case('plainq4')
    check(comp['short_paced']=='plainq4' and plain['archive']==comp['prior_short_only']['plainq4']
          and logits['archive']==joint['measurement_archive']
          and joint['formal_archive']==comp['archive'] and comp['artifact']==joint['artifact']==wheel
          and joint['formal']==formal and joint['measured']==measured and formal!=measured,
          'MOE_CONTROL_SOURCE')
    control=[]
    for i in range(19):
        stem=f'sequence-{i:02d}-'
        control.append([ref(stem+str(k)) for k in (0,5)])
    check([diff(a,b) for a,b in control]==comp['short']['control']['changed_by_pair'],'CONTROL_PAIRS')
    epochs=[r for pair in control for r in pair]
    support=[Counter(answer(r,i) for r in epochs) for i in range(3)]
    counts=[[dict(tokens=list(a),text=t,n=n) for (a,t),n in v.items()] for v in support]
    cases=[]
    for tag in (formal,measured):
        read1,sample,raw,review,_,h=read_case(tag)
        check(raw['archive']==joint['formal_archive' if tag==formal else 'measurement_archive']
              and review['build']['sha256']==wheel and
              review['listener']['measure']==(tag==measured),'WINDOW')
        for row in review['validated']:
            root='attempt-0/'+row['primitive']+'-'+row['mode']+'/'
            check(row['passed'] and row['audit'] and row['recovery_result']=='state_verified'
                  and all(r['idle_audit'] for r in row['ranks']),'RESTORED')
            if vocabulary:
                check(row['row']==12 and row['primitive']=='vocabulary_int8','VOCAB_CONTROL_SCOPE')
            check_clean(read1(root+'close'),read1(root+'idle'),persistent,vocabulary=vocabulary)
            for i,(phase,width) in enumerate(zip(PHASES,WIDTHS,strict=True)):
                check(read1(root+phase)['prompts']==get('sequence-00-'+str(i))['prompts'] and
                      len(read1(root+phase)['prompts'])==width,'COHORT')
            a,b=[sample(root+k) for k in ('base','restored')]
            changed=diff(a,b)
            check(row['off_token_difference']==bool(changed),'DRIFT_CHECK')
            observations=[]
            for i in range(3):
                x,y=answer(a,i),answer(b,i)
                observations.append(dict(choice=i,before=x[1],after=y[1],
                        baseline_control_count=support[i][x],restored_control_count=support[i][y]))
            cases.append(dict(tag=tag,public=row['public'],mode=row['mode'],order=a['started'],
                         changed=changed,observations=observations,base=a['raw_sha256'],
                         restored=b['raw_sha256'],idle=h['device/'+root+'idle.json'],
                         close=h['device/'+root+'close.json']))
    return dict(cases=sorted(cases,key=lambda c:(c['tag'],c['order'])),
                comparison=comp['short']['observed'],control=comp['short']['control'],
                distribution=counts,control_archive=plain['archive'],formal=comp['archive'],
                measured=logits['archive'],full_logits_after_clean=logits['post_clean'],
                exact=not any(r['changed'] for r in cases),qualification_granted=False)
