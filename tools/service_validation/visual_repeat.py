"""Same-launch OFF/OFF comparison. Use only observed common-prefix chosen token scores."""
from hashlib import sha256
import json
import math
from pathlib import Path


def check(flag, name):
    if not flag:
        raise ValueError('VISUAL_REPEAT_' + name)


def digest(raw):
    return sha256(raw).hexdigest()


def compare(left, right):
    first, second = left['choices'][0], right['choices'][0]
    prefix = left.get('prompt_token_ids')
    check(len(left['choices']) == len(right['choices']) == 1 and first['index'] == second['index'] == 0
          and left['id'] != right['id'] and prefix and prefix == right.get('prompt_token_ids')
          and len(prefix) == left['usage']['prompt_tokens'] == right['usage']['prompt_tokens'], 'PROMPT')
    ids = [first['token_ids'], second['token_ids']]
    check(len(ids[0]) == len(ids[1]) > 0 and all(type(t) is int and t >= 0 for v in ids for t in v),
          'IDS')
    paths = [(c.get('logprobs') or {}).get('content') for c in (first,second)]
    n = len(ids[0])
    split = next((i for i,(x,y) in enumerate(zip(*ids)) if x!=y),n)
    details = dict(prompt_tokens=len(prefix), choices=ids,
                   first_difference=split if split<n else None,
                   target_match=split, text_equal=first['message'].get('content')==second['message'].get('content'),
                   scored=0, mask=[False]*n, reference=None, replay=None, different_targets_chosen_logprobs=None,
                   observed_api_chosen_only=True, full_logits=False)
    if any(not p or len(p)!=n for p in paths):
        return dict(details,unavailable='INCOMPLETE_API')
    def finite(x):
        return type(x) in (float,int) and math.isfinite(x) and -9999 < x <= 0
    if split<n:
        # At divergence the API's chosen-token logprobs refer to DIFFERENT ids.
        # No inference from display strings or top-k membership.
        details['different_targets_chosen_logprobs'] = [p[split].get('logprob') if finite(p[split].get('logprob')) else None
                                for p in paths]
    indices = [i for i in range(split) if all(finite(p[i].get('logprob')) for p in paths)]
    if not indices:
        return dict(details,unavailable='NO_SHARED_TARGET' if not split else 'NO_FINITE_COMMON_SCORE')
    for label, path in zip(('reference','replay'),paths):
        # This offline reader only accepts the finite, aligned subset above.
        # Keep it usable with the installed service wheel, without loading the
        # legacy measurement driver. Test this formula against its reference.
        nll = -sum(path[i]['logprob'] for i in indices) / len(indices)
        details[label] = dict(status='FINITE', nll=nll, ppl=math.exp(nll) if nll < 709 else None)
    delta = details['replay']['nll'] - details['reference']['nll']
    return dict(details, scored=len(indices), mask=[i in indices for i in range(n)], delta_nll=delta,
                ppl_ratio=math.exp(delta) if delta<709 else None)


def replay(data, report):
    def wave(k):
        name='device/image-wave-'+str(k)
        rows=json.loads(data[name+'.json'])['wire']
        result={}
        for entry in rows:
            index=entry['request_sha256']
            check(index not in result,'DUPLICATE')
            raw,=[v for key,v in data.items() if key.startswith(name+'-image-') and
                  key.endswith('.raw') and digest(v)==entry['reply_sha256']]
            answer=json.loads(raw)
            check(answer['id']==entry['id'] and answer['choices'][0]['token_ids']==entry['tokens']
                  and answer['prompt_token_ids']==entry['prompt_token_ids'],'WIRE')
            result[index]=(entry,answer)
        return result
    desc=report['image_discovery']
    check(desc['no_control'] and not desc['trial'] and not desc['observed_calls'],'UNARMED')
    counts=desc['request_counts']
    x,y=wave(len(counts)-2),wave(len(counts)-1)
    check(len(x)==counts[-2]==counts[-1] and x.keys()==y.keys(),'SAMPLE')
    pairs=[]
    for key,(entry,answer) in x.items():
        second,rhs=y[key]
        check(entry['image']==second['image'] and entry['ended']<=second['started'],'PAIRED')
        row=compare(answer,rhs)
        pairs.append(dict(row,image=entry['image'],request=key,
                          replies=[entry['reply_sha256'],second['reply_sha256']]))
    changed=sum(r['first_difference'] is not None for r in pairs)
    check((changed==0) == desc['repeat_tokens_equal'],'SUMMARY')
    return dict(archive=report['archive'], wheel=report['build']['sha256'], pairs=pairs,
                token_changed=changed, text_changed=sum(not r['text_equal'] for r in pairs),
                scored=sum(r['scored'] for r in pairs),phase='OFF/OFF', qualification_granted=False)
