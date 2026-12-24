"""Offline API-visible effect comparison. Never read reasoning/tool payloads."""
import json
import re
import sys
from pathlib import Path
from collections import Counter
from dcatpfi_tools.effect_han_data import THIRD, SECOND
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
            if any(c.isalnum() for c in text[i-width+1:i+1]):
                if repeats>longest or (repeats==longest and width<period):
                    longest,period=repeats,width
            else:
                punctuation=max(punctuation,repeats)
    return dict(times=longest,width=period,punctuation=punctuation)


def body(stage):
    content=stage['content']
    check(content is None or type(content) is str and len(content)<=65536,'BODY_FORMAT')
    finish=stage['finish_reason']
    check(joint.label(finish),'FINISH_REASON')
    s=content or ''
    tallies=Counter(script_of(c) for c in s)
    return dict(length=len(s),empty=not s.strip(),truncated=finish=='length',finish=finish,
                loops=loops(s),replacement=s.count('\ufffd'),
                tier3=sum(c in THIRD for c in s),distinct_tier3=len(set(s)&THIRD),
                tier2=sum(c in SECOND for c in s),
                scripts={name:tallies[name] for name in SCRIPTS.values()})


def visible(receipts,facts):
    """The same generation and independent engine/API records are required.

    An empty response is an attempt. Coverage gaps do not become zeroes.
    """
    report=joint.merge(receipts,facts)
    events,_,_,_,_,_,meta=joint._events(receipts[1],facts['ordered_tp'])
    names=('baseline','active','after')
    trials=[]
    used=set()
    for attempt,row in zip(facts['attempts'],report['trials'],strict=True):
        rid=attempt['request']
        trial=attempt['api']
        check(trial['category'] in CATEGORIES and trial['scope']==attempt['scope']
              and trial['receipt']==receipts[1]['receipt'],'API_SCOPE')
        refs=[trial[n] for n in names]
        for item in refs:
            key=item['request']
            check(set(item)=={'content','finish_reason','input_sha256','params_sha256','request','source_ref'}
                  and re.fullmatch('[a-f0-9]{24}',key) and key not in used and joint.label(item['source_ref']),
                  'API_IDENTITY')
            used.add(key)
        for k in ('input_sha256','params_sha256'):
            check(re.fullmatch('[a-f0-9]{64}',refs[0][k]) and len({v[k] for v in refs})==1,'PAIR_MISMATCH')
        check(refs[1]['request']==rid and refs[1]['finish_reason']==row['finish_reason'],'API_REQUEST')
        view={n:body(trial[n]) for n in names}
        active=view['active']
        check(row['body_length']==active['length'],'API_BODY_LENGTH')
        before=view['baseline']
        comparable=trial['category']=='neutral_zh' and not before['empty'] and not active['empty']
        delta=dict(tier3=active['tier3']-before['tier3'],
                   repeats=active['loops']['times']-before['loops']['times'],
                   scripts={s:active['scripts'][s]-before['scripts'][s] for s in SCRIPTS.values()})
        # A description of the text, not a proof of impact or correctness.
        candidate=None
        name=facts['effect']
        if comparable:
            if name=='effect.repeat':
                candidate=active['loops']['times']>=3 and delta['repeats']>0
            elif name=='effect.rare_char':
                candidate=delta['tier3']>0
            elif name in SCRIPTS:
                target=SCRIPTS[name]
                candidate=(sum(before['scripts'].values())==0 and delta['scripts'][target]>0
                           and active['replacement']==0)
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
        trials.append(dict(request=rid,category=trial['category'],public=view,delta=delta,
                           runner_and_engine=row['stages'],visible_positions=observed,
                           text_candidate=candidate,unconfirmed=row['unconfirmed'],
                           same_after=refs[0]['content']==refs[2]['content']))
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
    if len(sys.argv)!=6:
        sys.exit('expected inject.json active.json clean.json after.json facts.json')
    rows=[json.loads(Path(arg).read_text(encoding='utf-8-sig')) for arg in sys.argv[1:]]
    print(json.dumps(visible(rows[:4],rows[4]),ensure_ascii=False,indent=2))
