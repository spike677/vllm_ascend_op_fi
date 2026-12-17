"""Compare the two independently scored OFF requests. Never impute an ON score."""
import math
from dcatpfi_tools.b3_effect import metric
from tools.effect_raw import token_sha


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def pair(before, after):
    check(before and len(before)==len(after),'PAIR_SHAPE')
    rows=[]
    scores=[[],[]]
    for i,(a,b) in enumerate(zip(before,after,strict=True)):
        orig=a['prompt_token_ids']
        target=a['token_ids']
        check(a['index']==b['index']==i and orig and b['prompt_token_ids']==orig
              and target and len(target)==len(b['token_ids']),'PAIR_ALIGNMENT')
        values=[(c.get('logprobs') or {}).get('token_logprobs') for c in (a,b)]
        check(all(v is None or len(v)==len(target) for v in values),'PAIR_LENGTH')
        for p,tok in enumerate(target):
            row=dict(choice=i,position=p,absolute_position=len(orig)+p,token=tok,
                     prefix_sha256=token_sha(orig+target[:p]),valid=False)
            rows.append(row)
            if b['token_ids'][:p]!=target[:p]:
                row['reason']='PREFIX_DIVERGED'
            elif b['token_ids'][p]!=tok:
                row['reason']='REFERENCE_TOKEN_NOT_SCORED'
            elif any(v is None or type(v[p]) not in (int,float) or not math.isfinite(v[p])
                     or v[p]>0 for v in values):
                row['reason']='SCORE_MISSING_OR_INVALID'
            else:
                row.update(valid=True,before=values[0][p],after=values[1][p])
                for buf,v in zip(scores,values,strict=True):
                    buf.append(dict(score=dict(status='FINITE',logprob=v[p])))
    result=dict(scope='independent_off_pair_only',choices=len(before),effective=len(scores[0]),
                requested=len(rows),positions=rows,qualification_granted=False)
    if scores[0]:
        a,b=map(metric,scores)
        delta=b['nll']-a['nll']
        result.update(baseline=a,restored=b,delta_nll=delta,
                      ppl_ratio=math.exp(delta) if delta<709 else None)
    return result
