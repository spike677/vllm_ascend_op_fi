"""Declarative trial proposals. Neither names nor model classes grant access."""
from .position_groups import review, obligation


def check_rules(rules):
    if not isinstance(rules,dict):
        raise ValueError('RULE_SET')
    for name,terms in rules.items():
        if not name or not isinstance(terms,list) or not terms:
            raise ValueError('EMPTY_RULE')
        for term in terms:
            if not isinstance(term,list) or len(term)!=3:
                raise ValueError('TERM')
            field,op,value=term
            if field not in ('methods','indexer_methods','compressed','token_topk','has_expert_selection','quant_apply',
                             'shape','stride','dtype','calls','nz','transpose','format','consumer','operator'):
                raise ValueError('NON_STRUCTURAL_FIELD')
            if op not in ('eq','contains','min') or value is None:
                raise ValueError('PREDICATE')


def matches(module,event,terms):
    features=module['features']
    out=event.get('first')
    while isinstance(out,list) and out:
        out=out[0]
    facts={**features,**(out if isinstance(out,dict) else {}),'calls':event.get('calls',0)}
    for key in ('consumer','operator'):
        if key in event:
            facts[key]=event[key]
    for field,op,value in terms:
        v=facts.get(field)
        if op=='eq' and not (type(v)==type(value) and value==v):return False
        if op=='contains' and not (isinstance(v,list) and value in v):return False
        if op=='min' and not (type(v)==type(value)==int and v>=value):return False
    return True


def component_match(r,key,terms):
    m=r['modules'][key]
    if any(field=='indexer_methods' for field,op,value in terms):
        child=key+'.indexer'
        if 'indexer' not in m['features'].get('children',[]) or child not in r['modules']:return False
        n=r['events'].get(key,{}).get('calls',0)
        if not n or r['events'].get(child,{}).get('calls')!=n:return False
        methods=r['modules'][child]['features'].get('methods',[])
        m=dict(m,features=dict(m['features'],indexer_methods=methods))
    return matches(m,r['events'].get(key,{}),terms)


def candidates(facts,rules):
    review(facts)
    check_rules(rules)
    if not all(r.get('detached') and not r.get('error') for r in facts):
        raise ValueError('INCOMPLETE_DISCOVERY')
    return {name:{str(r['rank']):[key for key,m in r['modules'].items()
             if component_match(r,key,terms)] for r in facts}
             for name,terms in rules.items()}


def regression(facts,workers,rules):
    """Join prior product bindings by object locator after structural screening.
    A prospective target still requires a live bootstrap check before a trial.
    """
    found=candidates(facts,rules)
    by={r['rank']:r for r in facts}
    if sorted(x['rank'] for x in workers)!=sorted(by) or not all(x['ok'] for x in workers):
        raise ValueError('PRODUCT_RANK_SET')
    bindings={w['rank']:w['value']['recipes'] for w in workers}
    if any(set(d)!=set(bindings[0]) for d in bindings.values()):
        raise ValueError('CATALOGUE_DRIFT')
    rows={}
    for name in sorted(bindings[0]):
        results=[]
        for rank,r in sorted(by.items()):
            rec=bindings[rank].get(name,{})
            targets=[t['name'] for t in rec.get('targets',[])]
            sites=found.get(name,{}).get(str(rank),[])
            missing=[]
            observed=[]
            for obj in targets:
                marker={'@runner.sampler':'@sample','@tp':'@tp.all_reduce'}.get(obj,obj)
                canonical=r.get('aliases',{}).get(marker,marker)
                event=r['events'].get(canonical,{})
                shared=canonical in r.get('aliases',{}).values()
                attributed=event.get('parent_calls',{}).get(marker,0)>0
                if event.get('calls',0)>0 and (not shared or (attributed and event.get('inside_dispatch'))):
                    observed.append(obj)
                elif canonical not in r['modules']:
                    missing.append(obj)
            state,reason='UNKNOWN','PRODUCT_BINDING_ONLY'
            if not rec:
                state,reason='NO_MATCHER','NO_PROVIDER'
            elif not rec.get('supported'):
                reason=rec.get('reason','NOT_SUPPORTED')
                state='INCOMPATIBLE' if 'SHA_REQUIRED' in reason or 'BARRIER_REQUIRED' in reason else 'NO_MATCHER'
            elif not (rec['environment']['allowed'] and rec['composition_gate']['eligible_for_role_trial']):
                state,reason='INCOMPATIBLE','EXISTING_ADMISSION_CLOSED'
            elif not targets or missing:
                reason='TARGET_OR_ALIAS_UNOBSERVED'
            elif name.startswith(('generic.weight.','b3.row2.weight_')) and any(
                    t.get('weight_dtype')!='torch.int8' or
                    r.get('params',{}).get(t['name']+'.weight',{}).get('dtype')!='int8'
                    for t in rec['targets']):
                state,reason='INCOMPATIBLE','B3_WEIGHT_LAYOUT'
            elif name in rules and not set(targets)<=set(sites):
                state,reason='NO_MATCHER','ADAPTER_FACTS_MISSING'
            elif len(observed)==len(targets) or name in rules:
                state,reason='MATCHED','STRUCTURAL_TRIAL_PENDING_LIVE_CHECK'
            results.append(dict(rank=rank,state=state,reason=reason,bindings=targets,observed=observed,
                                missing=missing,structural_candidates=sites,recipe_sha256=rec.get('recipe_sha256')))
        state=next(x for x in ('INCOMPATIBLE','NO_MATCHER','NOT_APPLICABLE','UNKNOWN','MATCHED')
                   if any(z['state']==x for z in results))
        if len({r['recipe_sha256'] for r in results})!=1:
            raise ValueError('RANK_RECIPE_DRIFT')
        rows[name]=dict(state=state,workers=results,obligation=obligation(name),qualification_granted=False)
    return rows

def development(facts,rules):
    """Independent proposals. No catalogue or product state is an input."""
    import hashlib,json
    raw=candidates(facts,rules)
    by={r['rank']:r for r in facts}
    result={}
    for name,ranks in raw.items():
        shared=sorted(set.intersection(*(set(s) for s in ranks.values())))
        evidence=[]
        for key in shared:
            workers=[]
            for rank,r in sorted(by.items()):
                event=r['events'].get(key,{})
                g=r['geometry']
                workers.append(dict(rank=rank,pid=r['pid'],groups={axis:g[axis] for axis in ('tp','ep','pp','dp')},
                    shard=g['vocab_shards'].get(key),quant_apply=r['modules'][key]['features'].get('quant_apply'),
                    calls=event.get('calls',0),operator=event.get('operator',[]),consumer=event.get('consumer',[])))
            evidence.append(dict(module=key,workers=workers))
        asymmetric={}
        for key in sorted(set.union(*(set(v) for v in ranks.values()))-set(shared)):
            asymmetric[key]=[dict(rank=rank,seen=key in ranks[str(rank)],
                 vocab=w['geometry']['vocab_shards'].get(key),ep=w['geometry'].get('expert_shards',{}).get(key),
                 kv=w['geometry'].get('kv',{}).get(key)) for rank,w in sorted(by.items())]
        result[name]=dict(asymmetric=asymmetric,state='CANDIDATE_REVIEW' if shared else
                          'OWNERSHIP_REVIEW' if asymmetric else 'NEED_OBSERVATION',
                    candidates=ranks,shared=evidence,obligation=obligation(name),qualification_granted=False,
                    rules_sha256=hashlib.sha256(json.dumps(rules[name],sort_keys=True).encode()).hexdigest())
    return result


def predict(facts,workers,rules,development_rules=None):
    proposals=development(facts,{**rules,**(development_rules or {})})
    return dict(development=proposals,regression=regression(facts,workers,rules))
