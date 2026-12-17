"""Inspect repeated development output changes without overriding the exact comparator."""
from collections import Counter
import json
import math
from pathlib import Path
import tarfile

from q4_compare19 import pack
from q4_preflight19 import check, sha, read
from service_plain_review20 import compare
from service_recovery20 import check_clean
from service_review20 import read_archive, OUTPUT
from service_audit20 import validate_archive
from service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_BUILDS, WHEEL, CONTRACT_WHEEL, OUTPUT_WHEEL, RANGE_WHEEL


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


def summarize(pairs,arrays,reference):
    counts={'first':Counter(),'second':Counter(),'array':Counter()}
    changes=[]
    consecutive=[]
    repeated=[]
    next_changes=[]
    for n,(a,b) in enumerate(pairs):
        check(a['ended']<=b['started'] and (not n or pairs[n-1][1]['ended']<=a['started']),'ORDER')
        one,two=diff(reference,a),diff(reference,b)
        counts['first'].update(one)
        counts['second'].update(two)
        changes.append(diff(a,b))
        if n:
            prev=diff(reference,pairs[n-1][1])
            for i in set(prev)&set(two):
                consecutive.append([n,i])
            for i in set(prev)&set(one):
                next_changes.append([n,i])
                if pairs[n-1][1]['answers'][i]['tokens']==a['answers'][i]['tokens']:
                    repeated.append([n,i])
    for x in arrays:
        counts['array'].update(diff(arrays[0],x))
    return dict(pair_count=len(pairs),pairs_changed=sum(bool(x) for x in changes),
                positions_changed=sum(map(len,changes)),changed_by_pair=changes,
                per_position={k:{str(i):v for i,v in sorted(c.items())} for k,c in counts.items()},
                consecutive_second=consecutive,second_then_next_first=next_changes,
                same_alternate_on_next_call=repeated)


def values(samples):
    return {(x['prompt_sha256'],i,tuple(a['tokens']),a['text']) for x in samples
            for i,a in enumerate(x['answers'])}


def audit(current='qad2',plain='plainq2',paired=None,*,artifact=WHEEL):
    get,sample,run,reviewed,d,h=read_case(current)
    _,ref,reference,_,_,_=read_case(plain)
    check(artifact in (WHEEL,CONTRACT_WHEEL) and run['build']['sha256']==artifact and
          len(reviewed['validated'])==19 and
          all(r['profile']=='q4-tp2' and r['hardware']=='Ascend910B4' and r['prefix']
              and r['async_scheduling'] for r in reviewed['profiles']),'DEVELOPMENT_ONLY')
    control=compare(plain,current)
    check(control==read(OUTPUT/(current+'-control.json')),'CONTROL')
    validate_archive(d,get,h,run)
    check(run['validated']==reviewed['validated'],'REPLAY')
    initial=sample('warm-up')
    clean=ref('baseline')
    folders=sorted([k[7:-9] for k in d if k.startswith('device/attempt-') and k.endswith('/base.json')],
                   key=lambda k:get(k+'base')['started'])
    check(len(folders)==19,'COVERAGE')
    pairs=[]
    evidence=[]
    for name in folders:
        out=get(name+'result')
        opened=get(name+'open')
        close=get(name+'close')
        idle=get(name+'idle')
        check(out['state']=='passed' and out['audit'] and out['restored'],'STATE')
        check_clean(close,idle,any(r['final'].get('physical_recovery') for r in close['ranks']))
        for action in (opened,close):
            proof=action['evidence']['applied']
            reset=proof['engine']['prefix_reset']
            check(proof['proof']['prefix_reset_verified'] and reset['success'] and
                  not any(reset[k] for k in ('active_sequences','aliases','batch_queue','duplicates',
                        'has_work','live_old_readers','requests','reusable_old_blocks')), 'RESET')
        a,b=sample(name+'base'),sample(name+'restored')
        check(initial['ended']<=a['started'] and bool(diff(a,b))==out['off_token_difference'],'OBSERVATION')
        pairs.append((a,b))
        evidence.append(dict(name=out['public'],mode=out['mode'],hashes={
            k:h['device/'+name+k+'.json'] for k in ('open','close','idle','result')}))
    matched=summarize(pairs,[ref('warm-up'),initial],clean)
    reference_output=[ref('warm-up'),clean]
    result=dict(artifact=artifact,window=current,archive=run['archive'],control=plain,
                comparison_sha256=sha(pack(control)),control_archive=reference['archive'],
                original=reference_output,pre_arm=initial,pairs=pairs,summary=matched,audit=evidence,
                count_unit='one HTTP prompt array',full_logits_available=False,qualification_granted=False)
    if paired:
        _,test,other,_,_,_=read_case(paired)
        comparison=compare(paired,current)
        checks=[(test(f'paired-{n:02d}-base'),test(f'paired-{n:02d}-restored')) for n in range(19)]
        arrays=[test('warm-up')]+[test(f'array-{n:02d}') for n in range(19)]
        check(all(not diff(ref('warm-up'),x) or x['prompt_sha256']==initial['prompt_sha256']
                  for x in arrays),'ARRAY_PROMPTS')
        reference_output=reference_output+arrays+[test('baseline')]+[x for p in checks for x in p]
        result['no_extension']=dict(control=paired,archive=other['archive'],pairs=checks,arrays=arrays,
            baseline=test('baseline'),summary=summarize(checks,arrays,clean),comparison=comparison)
    observed=values([initial]+[x for p in pairs for x in p])
    result['unseen_without_extension']=sorted(observed-values(reference_output))
    return result


if __name__=='__main__':
    import sys
    obj=audit(*sys.argv[1:])
    (OUTPUT/(obj['window']+'-paired.json')).write_bytes(pack(obj))
    print(obj['summary'],len(obj['unseen_without_extension']))
    if 'no_extension' in obj:
        print(obj['no_extension']['summary'])
