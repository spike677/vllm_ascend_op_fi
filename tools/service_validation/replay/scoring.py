"""Match sampled tokens and fixed-reference scores without imputing missing rows."""
import json
import math
from .metrics import metric, token_sha
from .receipts import check

STAGES=('baseline','fault','restored')


def choices(raw,record):
    items=sorted(json.loads(raw)['choices'],key=lambda c:c['index'])
    check(items and all(type(c['index']) is int and c['index']==i and c['token_ids']
                        for i,c in enumerate(items)) and
          len(items)==len(record['prompts']) and
          [c['token_ids'] for c in items]==record['tokens'] and
          [c['text'] for c in items]==record['text'],'CHOICE_INDEX_OR_CONTENT')
    return items


def scores(groups):
    check(len(groups)==3 and len({len(group) for group in groups})==1,'EFFECT_MASK')
    if not groups[0]:
        return None
    result={stage:metric([dict(score=dict(status='FINITE',logprob=v)) for v in group])
            for stage,group in zip(STAGES,groups,strict=True)}
    for stage in STAGES[1:]:
        delta=result[stage]['nll']-result['baseline']['nll']
        result[stage].update(delta_nll=delta,ppl_ratio=math.exp(delta) if delta<709 else None)
    return result


def finite_score(x):
    return type(x) in (float,int) and math.isfinite(x) and -9999 < x <= 0


def api(choice,position):
    values=(choice.get('logprobs') or {}).get('token_logprobs')
    if values is None:
        return None
    check(len(values)==len(choice['token_ids']),'SCORE_LENGTH')
    return values[position]


def stage_health(items,rows):
    vals=[api(c,i) for c in items for i in range(len(c['token_ids']))]
    count=sum(x is not None for x in vals)
    return dict(candidates=len(rows),
                nonfinite_logits=sum(r['special'] for r in rows) if rows else None,
                selected_scores=count,
                invalid_or_clamped=sum(x is not None and not finite_score(x) for x in vals),
                nonfinite_selected=sum(type(x) in (float,int) and not math.isfinite(x)
                                       for x in vals) if count else None)


def bind(rows,items):
    """A trace has no request IDs. Never use row index as choice index.

    Match a greedy token and its full-vocabulary probability within one RPC.
    All positions must admit a one-to-one assignment. Ambiguous positions only
    reuse explicit API token scores or bit-identical candidate distributions.
    """
    if not rows:
        return {},'NO_LOGITS'
    if any(row['special'] for row in rows):
        return {},'NONFINITE_LOGITS'
    edges={}
    for c in items:
        for j,t in enumerate(c['token_ids']):
            lp=api(c,j)
            # Float32 service vs offline double. This is an association check only.
            edges[c['index'],j]=[i for i,r in enumerate(rows)
                if finite_score(lp) and 0<=t<len(r['vector']) and
                r['vector'][t]==r['top'] and abs(float(r['vector'][t])-lp)<5e-5]
    if len(edges)>len(rows) or any(not a for a in edges.values()):
        return {},'TRACE_UNRESOLVED'
    def feasible(pair):
        fixed,chosen=pair
        owners={chosen:fixed}
        def take(k,seen):
            for i in edges[k]:
                if i in seen or i==chosen:
                    continue
                seen.add(i)
                if i not in owners or take(owners[i],seen):
                    owners[i]=k
                    return True
            return False
        return all(take(k,set()) for k in edges if k!=fixed)
    bound={}
    for k,opts in edges.items():
        match=[rows[i] for i in opts if feasible((k,i))]
        if not match:
            return {},'TRACE_UNRESOLVED'
        if len({r['sha256'] for r in match})==1:
            bound[k]=match
    for c in items:
        last=-1
        for j in range(len(c['token_ids'])):
            match=bound.get((c['index'],j))
            if not match:
                continue
            if last>=min(x['step'] for x in match):
                # Coalesced equal vectors remain usable only if the order is unambiguous.
                return {},'UNPROVEN_STEP_ORDER'
            last=max(x['step'] for x in match)
    return bound,('COMPLETE' if len(edges)==len(rows) else 'EXCESS_ROWS_RESOLVED') if len(bound)==len(edges) else 'AMBIGUOUS_ROWS'


def triple(parts,rows,*,skip_text=False):
    check(len(parts)==len(rows)==3 and all(p[0]['prompts']==parts[0][0]['prompts']
          for p in parts),'SCORE_REQUEST')
    items=[choices(raw,doc) for doc,raw in parts]
    wire=None
    if any(p[0].get('score_request',{}).get('logprobs') is not None for p in parts):
        from tools.service_validation.score_response import selected_scores
        check(skip_text and all('score_request' in p[0] for p in parts),'WIRE_STAGE_IDENTITY')
        wire=[selected_scores(p[0],c) for p,c in zip(parts,items,strict=True)]
    configs=[p[0].get('sampling') for p in parts]
    check(configs[0]==configs[1]==configs[2],'SCORE_SAMPLING_PROTOCOL')
    random=False
    if configs[0] is not None:
        config=configs[0]
        temp=config['temperature']
        check(type(temp) in (int,float) and math.isfinite(temp) and temp>=0 and
              type(config['seed']) is int and config['ignore_eos'] is True,'SCORE_SAMPLING_FIELDS')
        random=temp>0
    if random:
        # Free sampling can legitimately select a nonmaximum. A coincident
        # argmax elsewhere cannot bind an anonymous logit row to this choice.
        traces=[({}, 'NO_LOGITS' if not v else 'NONFINITE_LOGITS' if any(r['special'] for r in v)
                 else 'RANDOM_UNBOUND') for v in rows]
    else:
        traces=[bind(v,c) for v,c in zip(rows,items,strict=True)]
    status=[t[1] for t in traces]
    outputs=[]
    summary=[[],[],[]]
    for i,cs in enumerate(zip(*items,strict=True)):
        prompts=[c.get('prompt_token_ids') for c in cs]
        check(prompts[0] and prompts[0]==prompts[1]==prompts[2],'SCORE_PROMPT_IDS')
        prompt=prompts[0]
        tokens=[c['token_ids'] for c in cs]
        for seq in [prompt,*tokens]:
            token_sha(seq)
        ref=tokens[0]
        check(all(len(r)==len(ref) for r in tokens),'SCORE_LENGTH')
        details=[]
        per=[[],[],[]]
        for pos,t in enumerate(ref):
            prefix=prompt+ref[:pos]
            row=dict(position=pos,absolute_position=len(prefix),token=t,
                     prefix=token_sha(prefix),valid=False)
            details.append(row)
            if any(r[:pos]!=ref[:pos] for r in tokens):
                row.update(reason='PREFIX_DIVERGED')
                continue
            scores_api=[api(c,pos) for c in cs]
            if 'NONFINITE_LOGITS' in status:
                row.update(reason='NONFINITE_LOGITS')
                continue
            if any(s is not None and not finite_score(s) for s in scores_api):
                row.update(reason='INVALID_LOGPROB')
                continue
            candidates=[a.get((i,pos)) for a,_ in traces]
            if all(candidates):
                check(all(t<len(x[0]['vector']) for x in candidates),'TARGET_OUT_OF_VOCAB')
                vals=[float(x[0]['vector'][t]) for x in candidates]
                row.update(method='FULL_BF16',trace=[dict(sha256=x[0]['sha256'],
                      locations=[[r['step'],r['row']] for r in x]) for x in candidates])
            elif all(r[pos]==t for r in tokens) and all(map(finite_score,scores_api)):
                vals=scores_api
                row.update(method='API_ACTUAL_TOKEN')
            else:
                row.update(reason='TARGET_SCORE_MISSING')
                continue
            check(all(map(finite_score,vals)),'EFFECT_SCORE')
            row.update(valid=True,logprob=vals)
            for a,b,v in zip(summary,per,vals,strict=True):
                a.append(v)
                b.append(v)
        outputs.append(dict(choice=i,prompt=token_sha(prompt),reference=token_sha(ref),
            mask=[int(x['valid']) for x in details],positions=details,score=scores(per),
            text_changed=None if skip_text else cs[0]['text']!=cs[1]['text'],
            restored_text_changed=None if skip_text else cs[0]['text']!=cs[2]['text'],
            tokens_changed=tokens[0]!=tokens[1],restored_tokens_changed=tokens[0]!=tokens[2]))
    return dict(**({'wire':wire} if wire is not None else {}),trace=status,health=[stage_health(c,r) for c,r in zip(items,rows,strict=True)],
                samples=len(outputs),scored_samples=sum(bool(x['score']) for x in outputs),
                effective=len(summary[0]),requested=sum(len(x['positions']) for x in outputs),
                score=scores(summary),choices=outputs)


def permits_off_pair(artifact,row):
    """Validate a sealed token-only trial before reading the two extra OFF RPCs."""
    if __package__ == 'replay':
        from service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_WHEEL, RANGE_V41_WHEEL
    else:
        from ..service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_WHEEL, RANGE_V41_WHEEL
    routes={OUTPUT_WHEEL:(23,'projection.nonfinite','output_inf','3.1.0'),
            REPLAY_OUTPUT_WHEEL:(23,'projection.nonfinite','output_inf','3.2.0'),
            RANGE_V41_WHEEL:(39,'matmul.accumulation_range','full_k_cancellation','3.0.0')}
    return routes.get(artifact)==tuple(row.get(k) for k in ('row','public','primitive','semantic'))
