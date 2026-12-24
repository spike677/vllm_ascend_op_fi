"""Offline API-visible effect comparison. Never read reasoning/tool payloads."""
import json
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict
from dcatpfi_tools.effect_han_data import THIRD, SECOND, COMPLEX_HAN
from dcatpfi_tools.effect_channels import SCRIPTS, script_of
if __package__:
    from . import effect_join as joint
else:
    # Only the sibling verifier shipped with this local review.
    import importlib.util
    spec=importlib.util.spec_from_file_location('effect_join',Path(__file__).with_name('effect_join.py'))
    joint=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(joint)

check=joint.check
STAGES=('baseline','active','after')
FAILED={'error','failed','cancelled','canceled','abort','aborted','timeout'}
CATEGORIES=('neutral_zh','numeric','intentional_repeat','code','multilingual','other')


def loops(text):
    """Longest adjacent exact recurrence. Avoid interpreting punctuation as a phrase."""
    longest=punctuation=period=0
    for width in range(1,min(48,len(text)//2)+1):
        span=0
        for i in range(width,len(text)):
            span=span+1 if text[i]==text[i-width] else 0
            if span<width or span%width:
                continue
            repeats=1+span//width
            if '\ufffd' in text[i-width+1:i+1]:
                continue
            if any(c.isalnum() for c in text[i-width+1:i+1]):
                if repeats>longest or (repeats==longest and width<period):
                    longest,period=repeats,width
            else:
                punctuation=max(punctuation,repeats)
    return dict(times=longest,width=period,punctuation=punctuation)


def body(stage,pool=None):
    content=stage['content']
    check(content is None or type(content) is str and len(content)<=65536,'BODY_FORMAT')
    finish=stage['finish_reason']
    check(joint.label(finish),'FINISH_REASON')
    s=content or ''
    tallies=Counter(script_of(c) for c in s)
    population=COMPLEX_HAN if pool is None else pool
    return dict(candidate_han=sum(c in population for c in s),
                length=len(s),empty=not s.strip(),truncated=finish=='length',finish=finish,
                loops=loops(s),replacement=s.count('\ufffd'),
                complex_han=sum(c in COMPLEX_HAN for c in s),distinct_complex=len(set(s)&COMPLEX_HAN),
                tier3=sum(c in THIRD for c in s),distinct_tier3=len(set(s)&THIRD),
                tier2=sum(c in SECOND for c in s),
                scripts={name:tallies[name] for name in SCRIPTS.values()})


def _answer(name,trial,used,pool=None):
    check(trial['category'] in CATEGORIES,'CATEGORY')
    refs=[trial[n] for n in STAGES]
    for item in refs:
        key=item['request']
        check(set(item)=={'content','finish_reason','input_sha256','params_sha256','request','source_ref'}
              and re.fullmatch('[a-f0-9]{24}',key) and key not in used and joint.label(item['source_ref']),
              'API_IDENTITY')
        used.add(key)
    for k in ('input_sha256','params_sha256'):
        check(re.fullmatch('[a-f0-9]{64}',refs[0][k]) and len({v[k] for v in refs})==1,'PAIR_MISMATCH')
    view={n:body(trial[n],pool) for n in STAGES}
    failures=[n for n in STAGES if view[n]['finish'] in FAILED]
    available={n for n in STAGES if n not in failures and not view[n]['empty']}
    active=view['active']
    before=view['baseline']
    comparable=trial['category']=='neutral_zh' and {'baseline','active'}<=available
    delta=dict(candidate_han=active['candidate_han']-before['candidate_han'],
               complex_han=active['complex_han']-before['complex_han'],
               tier3=active['tier3']-before['tier3'],
               punctuation=active['loops']['punctuation']-before['loops']['punctuation'],
               repeats=active['loops']['times']-before['loops']['times'],
               scripts={s:active['scripts'][s]-before['scripts'][s] for s in SCRIPTS.values()})
    # A description of the text, not a proof of impact or correctness.
    candidate=None
    if comparable:
        if name=='effect.repeat':
            candidate=((active['loops']['times']>=3 and delta['repeats']>0) or
                       (active['loops']['punctuation']>=3 and delta['punctuation']>0))
        elif name=='effect.rare_char':
            candidate=delta['candidate_han']>0
        elif name in SCRIPTS:
            target=SCRIPTS[name]
            candidate=(sum(before['scripts'].values())==0 and delta['scripts'][target]>0
                       and active['replacement']==0)
    # Compare each pair on its own evidence. Equal empty/error responses say
    # nothing about the public answer, and a match is never proof of clean.
    return dict(request=refs[1]['request'],category=trial['category'],public=view,
                delta=delta if {'baseline','active'}<=available else None,
                text_candidate=candidate,failed=failures,
                same_after=(refs[0]['content']==refs[2]['content']
                            if {'baseline','after'}<=available else None))


def _totals(rows):
    stages={}
    for name in STAGES:
        results=[r['public'][name] for r in rows if name not in r['failed']]
        empty=sum(s['empty'] for s in results)
        stages[name]=dict(failed=len(rows)-len(results),empty=empty,nonempty=len(results)-empty,
                          truncated=sum(s['truncated'] for s in results),
                          finish_reasons=dict(Counter(r['public'][name]['finish'] for r in rows)))
    active=stages['active']
    return dict(attempts=len(rows),failed=sum(bool(r['failed']) for r in rows),
                empty=active['empty'],truncated=active['truncated'],stages=stages,
                comparable=sum(r['text_candidate'] is not None for r in rows),
                text_candidates=sum(r['text_candidate'] is True for r in rows),
                after_comparable=sum(r['same_after'] is not None for r in rows),
                after_equal=sum(r['same_after'] is True for r in rows))


def answers(facts,pool=None):
    """Standalone public-answer comparison. No Worker, connector or engine trace required."""
    used=set()
    rows=[_answer(facts['effect'],item,used,pool) for item in facts['trials']]
    groups=defaultdict(list)
    for item,row in zip(facts['trials'],rows,strict=True):
        groups[row['category'],item['baseline']['params_sha256']].append(row)
    breakdown=[dict(category=category,params_sha256=params,**_totals(group))
               for (category,params),group in sorted(groups.items())]
    return dict(effect=facts['effect'],**_totals(rows),by_category_params=breakdown,
                candidate_basis='unicode_screen' if pool is None else 'worker_pool',
                trials=rows,qualified=False)


def visible(receipts,facts):
    """The same generation and independent engine/API records are required.

    An empty response is an attempt. Coverage gaps do not become zeroes.
    """
    report=joint.merge(receipts,facts)
    events,_,_,_,_,_,meta=joint._events(receipts[1],facts['ordered_tp'])
    trials=[]
    used=set()
    for attempt,row in zip(facts['attempts'],report['trials'],strict=True):
        rid=attempt['request']
        trial=attempt['api']
        check(trial['category'] in CATEGORIES and trial['scope']==attempt['scope']
              and trial['receipt']==receipts[1]['receipt'],'API_SCOPE')
        summary=_answer(facts['effect'],trial,used)
        active=summary['public']['active']
        check(summary['request']==rid and active['finish']==row['finish_reason'],'API_REQUEST')
        check(row['body_length']==active['length'],'API_BODY_LENGTH')
        # An authoritative parser map links committed positions to visible text.
        # With no such map the text observations remain available independently.
        observed=None
        mapping=trial.get('final_channels')
        if mapping is not None:
            check(joint.label(trial.get('parser_ref')) and type(mapping) is list and
                  len(mapping)==row['committed'] and
                  all(m in (*joint._CHANNELS,'control') for m in mapping),'PARSER_MAP')
            first=attempt['engine']['first']
            visible=[p for p,x in enumerate(mapping,first) if x=='body']
            check(bool(visible)==bool(active['length']),'VISIBLE_AXIS')
            if row['stages'] is not None and 'unknown' not in mapping:
                observed=joint._counts(events[rid],visible,meta.get(rid))
                if rid in meta:
                    observed['predicted_body']=sum(meta[rid][p]&7==3 for p in visible)
                    observed['changed_outside_body']=row['changed']-observed['changed']
        trials.append(dict(**summary,runner_and_engine=row['stages'],visible_positions=observed,
                           unconfirmed=row['unconfirmed']))
    n=len(trials)
    matched=sum(t['text_candidate'] is True for t in trials)
    empty=sum(t['public']['active']['empty'] for t in trials)
    return dict(attempts=n,empty=empty,nonempty=n-empty,truncated=sum(
        t['public']['active']['truncated'] for t in trials),text_candidates=matched,
        comparable=sum(t['text_candidate'] is not None for t in trials),
        candidate_fraction_all=matched/n if n else None,
        candidate_fraction_nonempty=matched/(n-empty) if n>empty else None,
        trials=trials,joint_requests=report['joint_requests'],qualified=False)


if __name__=='__main__':
    if len(sys.argv) in (3,5) and sys.argv[1]=='--answers':
        subset=None
        if len(sys.argv)==5:
            check(sys.argv[3]=='--han-pool','POOL_ARGUMENTS')
            if __package__:
                from .effect_glyph_review import load_pool
            else:
                spec=importlib.util.spec_from_file_location('glyph',Path(__file__).with_name('effect_glyph_review.py'))
                glyph=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(glyph)
                load_pool=glyph.load_pool
            subset=set(load_pool(sys.argv[4]).values())
        result=answers(json.loads(Path(sys.argv[2]).read_text(encoding='utf-8-sig')),subset)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        sys.exit(0)
    if len(sys.argv)!=6:
        sys.exit('expected inject.json active.json clean.json after.json facts.json')
    rows=[json.loads(Path(arg).read_text(encoding='utf-8-sig')) for arg in sys.argv[1:]]
    print(json.dumps(visible(rows[:4],rows[4]),ensure_ascii=False,indent=2))
