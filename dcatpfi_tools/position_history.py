"""Import retained receipts. Past attempts never transfer permissions between builds."""
import json
import re
from collections import Counter
from .records import digest, selected_trial


def classify(arm, close, outcome, probe=False):
    raw = arm.get('error') or arm.get('reason') or ''
    nonowner = close.get('non_owner',False)
    c = close.get('counts') if probe else close
    c = c or {}
    proof = dict(writes=c.get('writes'),reads=c.get('reads'),changed=c.get('changed'),
                 failed=c.get('failed',c.get('failures')),non_owner=nonowner)
    if raw or arm.get('opened') is False or not arm.get('ok',True):
        stage,code = '安装','ATTACH_REFUSED'
    elif close.get('error') or not close or close.get('restored') is False or (
            outcome and outcome.get('after')!=outcome.get('baseline')):
        stage,code = '恢复','RESTORATION_UNPROVEN'
        raw=close.get('error','')
    elif outcome.get('error') or (not nonowner and (not proof['writes'] or not proof['changed'])):
        stage,code = '写入','NO_CHANGE'
        raw=str(outcome.get('error') or '')
    elif proof['failed'] or proof['reads']!=proof['writes']:
        stage,code = '消费','CONSUMPTION_UNPROVEN'
    elif probe and (close.get('state')!='idle' or close.get('pins') or close.get('inflight')):
        stage,code = '恢复','CLEAN_INCOMPLETE'
    else:stage=code=None
    original=re.search(r'(?:^|: ?)([A-Z][A-Z0-9_]{2,})',raw.strip().split('\n')[-1])
    return dict(proof,stage=stage,raw_code=original[1] if original else None,analysis_code=code,
                raw_text=raw,restored=close.get('restored') if not probe else close.get('state')=='idle')


def take(path,manifest):
    def read(k):return json.loads((path/(k+'.json')).read_bytes())
    def ranks(data):
        if isinstance(data,dict):data=data['results']
        out={r['rank']:r for r in data}
        if len(out)!=len(data):raise ValueError('DUPLICATE_RANK')
        return out
    for fn in sorted(manifest):
        if fn.endswith('-inject.json'):
            key=fn[:-len('-inject.json')]
            name=key.split('--')[0]
            group={}
            for action in ('inject','query','clean'):
                file=key+'-'+action
                rows=read(file)['ranks'] if file+'.json' in manifest else []
                group[action]=ranks({ 'results':[{**w['value']['proof'],'ok':w.get('ok',True)} for w in rows] })
            files={n:h for n,h in manifest.items() if n.startswith(key+'-')}
            outcome=read(key+'-outcome') if key+'-outcome.json' in files else {}
            for rank in sorted(set().union(*group.values())):
                arm,query,closed=[group[a].get(rank,{}) for a in ('inject','query','clean')]
                site=arm.get('site') or closed.get('site','@unbound')
                proof=classify(arm,closed,outcome)
                if not arm or not query or not closed or not outcome or any(
                    p.get('site')!=site or p.get('name')!=name or p.get('pid')!=arm.get('pid') or not p.get('ok')
                    for p in (arm,query,closed)) or any(query.get(k)!=closed.get(k) for k in ('writes','reads')):
                    proof.update(stage='恢复',analysis_code='INCOMPLETE_COMMAND_SEQUENCE')
                yield dict(window=path.name,mechanism=name,site=site,rank=rank,evidence_sha256=digest(files),
                           arm_sha256=manifest[fn],query_sha256=files.get(key+'-query.json'),
                           close_sha256=files.get(key+'-clean.json'),**proof)
            continue
        if not fn.endswith('-arm.json'):continue
        key=fn[:-len('-arm.json')]
        challenge=key.endswith('-challenge')
        name=key.removesuffix('-challenge').split('--')[0]
        opened=read(key+'-arm')
        probe=isinstance(opened,dict)
        arms=ranks(opened)
        close=key+('-clean' if probe else '-close')
        closes=ranks(read(close)) if close+'.json' in manifest else {}
        outcome=read(key+'-outcome') if key+'-outcome.json' in manifest else {}
        files={n:h for n,h in manifest.items() if n.startswith(key+'-')}
        for rank in sorted(set(arms)|set(closes)):
            arm,c=arms.get(rank,{}),closes.get(rank,{})
            site=c.get('site') or ('@registry' if challenge else '@probe' if probe else '@unbound')
            evidence=classify(arm,c,outcome,probe)
            if challenge:
                evidence.update(resolved=arm.get('resolved',[]),provider=arm.get('provider'))
                if c.get('audit') and not any(c['audit'].get(f) for f in ('owner','recovery_required','pending','kv_leases','snapshots')):
                    evidence['restored']=True
            if not arm:evidence.update(stage='安装',analysis_code='MISSING_RANK')
            yield dict(window=path.name,mechanism=name,site=site,rank=rank,
                       evidence_sha256=digest(files),arm_sha256=manifest[fn],
                       close_sha256=manifest.get(close+'.json'),**evidence)
