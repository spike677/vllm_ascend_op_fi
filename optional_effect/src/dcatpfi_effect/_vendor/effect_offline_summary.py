"""Offline scalar metrics from original EFFECT-RAW records; no E1--E4 thresholds."""
import math
import statistics
from collections import Counter


def prompt_summary(prompt, *, nonfinite=False):
    if nonfinite:
        return dict(baseline_mean=None,fault_mean=None,delta_mean=None,positions=0,
                    reason='NONFINITE_FAULT_LOGITS')
    if not isinstance(prompt,dict) or prompt.get('api_supported') is not True:
        return dict(baseline_mean=None,fault_mean=None,delta_mean=None,positions=0,
                    reason=(prompt or {}).get('limitation') or 'API_PROMPT_NOT_COLLECTED')
    phases=prompt.get('phases',{})
    def index(rows):
        result={}
        for row in rows:
            for value in row.get('positions',[]):
                key=(row.get('logical_request'),row.get('reference_sha256'),value.get('position'),value.get('token_id'))
                nll=value.get('nll')
                if None in key or key in result or type(nll) not in (int,float) or not math.isfinite(nll):
                    raise ValueError('API_PROMPT_NLL_JOIN_INVALID')
                result[key]=nll
        return result
    a=index(phases.get('baseline',[]));b=index(phases.get('fault',[]))
    if not a or not b or set(a)!=set(b):
        return dict(baseline_mean=statistics.mean(a.values()) if a else None,
                    fault_mean=statistics.mean(b.values()) if b else None,delta_mean=None,positions=0,
                    reason=prompt.get('fault_unavailable') or 'API_PROMPT_MATCHED_POSITIONS_UNAVAILABLE')
    return dict(baseline_mean=statistics.mean(a.values()),fault_mean=statistics.mean(b.values()),
                delta_mean=statistics.mean(b[k]-a[k] for k in a),positions=len(a),reason=None,
                method='COMPLETIONS_PROMPT_LOGPROBS_PREFILL_NOT_DECODE')


def summarize(record):
    fault=[];teacher=[];nonfinite=0;first_nonfinite=None
    for worker in sorted(record['workers'],key=lambda w:w['rank']):
        for phase in worker['phases']:
            for row in phase.get('logits',[]):
                stat=row.get('statistics')
                if not isinstance(stat,dict):continue
                if phase['phase']=='fault':
                    fault.append(stat)
                    n=sum(stat.get('fault_nonfinite',{}).get(k,0) for k in ('nan','posinf','neginf'))
                    nonfinite+=n
                    if n and first_nonfinite is None:
                        first_nonfinite=dict(rank=worker['rank'],request=row['logical_request'],position=row['position'])
                elif phase['phase']=='fault_tf' and phase.get('teacher_forcing') is True and row['position']>0 and stat.get('same_prefix') is True:
                    teacher.append(stat)
    def numbers(rows,key):
        return [r[key] for r in rows if type(r.get(key)) in (int,float) and math.isfinite(r[key])]
    def avg(values):return statistics.mean(values) if values else None
    def summary(key):
        values=numbers(fault,key)
        return dict(mean=avg(values),maximum=max(values) if values else None,positions=len(values))
    nll=[(s['base_nll'],s['fault_nll']) for s in teacher if all(type(s.get(k)) in (int,float) and math.isfinite(s[k]) for k in ('base_nll','fault_nll'))]
    nll_reason=('NONFINITE_FAULT_LOGITS' if nonfinite else
                'FORCED_DECODE_NLL_INCOMPLETE' if len(nll)!=len(teacher) else
                None if nll else 'NO_SAME_PREFIX_REFERENCE_FORCED_DECODE_POSITIONS')
    delta=avg([f-b for b,f in nll]) if not nll_reason else None
    try:ppl=math.exp(delta) if delta is not None else None
    except OverflowError:ppl=None;nll_reason='PPL_RATIO_OVERFLOW'
    kl=summary('kl_base_fault');js=summary('js');relative=summary('relative_l2')
    if nonfinite:kl=dict(mean=None,maximum=None,positions=0,reason='NONFINITE_FAULT_LOGITS')
    ranks=numbers(fault,'baseline_token_fault_rank')
    top=[s['top1_equal'] for s in fault if type(s.get('top1_equal')) is bool]
    changes=[g.get('first_divergence') for g in record.get('generation',[]) if type(g.get('first_divergence')) is int]
    text=[g['base_text']!=g['fault_text'] for g in record.get('generation',[]) if all(k in g for k in ('base_text','fault_text'))]
    labels=Counter()
    for answer in record.get('answers',[]):
        review=answer.get('answer_review')
        label=review.get('label') if isinstance(review,dict) else review
        labels[label if isinstance(label,str) and label else 'UNREVIEWED']+=1
    prompt=prompt_summary(record.get('prompt_logprobs'),nonfinite=bool(nonfinite))
    return dict(mechanism=record['mechanism'],owner=record['owner'],
        delta_nll_mean=delta,ppl_ratio=ppl,nll_reason=nll_reason,forced_decode_positions=len(nll),
        kl=kl,js=js,top1_agreement=avg([int(v) for v in top]),
        reference_token_fault_rank_median=statistics.median(ranks) if ranks else None,
        relative_l2=relative,nonfinite_count=nonfinite,nonfinite_count_basis='sum_of_rank_local_fault_logits',
        first_nonfinite=first_nonfinite,first_divergent_token=min(changes) if changes else None,
        text_changed=any(text) if text else None,answer_review_counts=dict(labels),
        api_prompt_nll=prompt,api_prompt_nll_reason=prompt['reason'],
        effect_grade=None,qualification_granted=False)


def main():
    import argparse,hashlib,json
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    results=[]
    for path in args.raw:
        data=path.read_bytes();record=json.loads(data)
        if record.get('schema')!='dcat.effect_raw.v1':
            raise ValueError('EFFECT_RAW_SCHEMA_REQUIRED:'+str(path))
        results.append(dict(original=dict(path=str(path.resolve()),bytes=len(data),
                            sha256=hashlib.sha256(data).hexdigest()),summary=summarize(record)))
    report=dict(schema='dcat.offline_effect_summary.v1',records=results,qualification_granted=False,
                metric_basis='rank-local fault observations; teacher-forced decode excludes position 0')
    # Refuse to overwrite an earlier derived report by accident.
    with args.output.open('x',encoding='utf8',newline='\n') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
