"""Same runner for TP2+EP2 and TP8+EP8. Dedicated isolated API server only."""
import secrets
from rules17 import require,plan,verify
from geometry import predict

def run(call,save,model,served,world,selected=None,discovery=False):
    cases,pin=plan(model)
    geo=predict(model,world,world)
    boots=None
    if selected is not None:
        cases=[x for x in cases if x['row']==selected]
        require(len(cases)==1,'NOT_IN_PLAN')
    for case in cases:
        session=secrets.token_hex(16)
        prefix='row'+str(case['row'])+'-'
        targets=None
        def request(key):
            raw=call('/v1/completions',dict(model=served,**case['request']),600)
            save(prefix+key,raw)
            require(raw['usage']['prompt_tokens']==64 and raw['usage']['completion_tokens']==1,'SCOPE')
            choice,=raw['choices']
            token,=choice['token_ids']
            return token
        def paused():
            require(not call('/is_paused')['is_paused'],'EXTERNAL_PAUSE')
            require(call('/pause?mode=wait&clear_cache=false',{})['status']=='paused','DRAIN')
        def resume():require(call('/resume',{})['status']=='resumed','RESUME')
        def rpc(op):
            nonlocal boots,targets
            d=dict(model=model,sha=pin,op=op,session=session,row=case['row'],boots=boots,targets=targets)
            reply=call('/collective_rpc',dict(method='incremental17',args=[d],timeout=180),205)
            save(prefix+op,reply)
            rows=sorted(reply['results'],key=lambda r:r['rank'])
            require([x['rank'] for x in rows]==list(range(world)),'RANKS')
            for x,g in zip(rows,geo):
                require(x.get('ok') is True,str(x))
                require(x['session']==session and x['op']==op and x['geometry']==g,'IDENTITY')
                require(x['idle']==(op in ('identity','clean','verify')),'STATE')
            current=[x['boot'] for x in rows]
            require(len(set(current))==world and (boots is None or boots==current),'BOOT')
            boots=current
            if op in ('identity','arm','verify'):
                found=[x['target'] for x in rows]
                require(found==[found[0]]*world and (targets is None or found==targets),'DIVERGENCE')
                targets=found
            return rows
        before=request('base')
        require(before==request('repeat'),'UNSTABLE')
        paused()
        rpc('identity')
        print(model,case['row'],case['variant'],targets[0],flush=True)
        if discovery:
            rpc('verify')
            resume()
            continue
        rpc('arm')
        resume()
        try:fault=request('fault')
        finally:
            paused()
            observed=rpc('disarm')
            rpc('clean')
            rpc('verify')
            resume()
        after=request('after')
        call('/health')
        require(after==before,'DRIFT')
        verify(observed,case,world)
        save(prefix+'result',dict(model=model,row=case['row'],variant=case['variant'],site=targets[0],
             request=case['request'],manifest=pin,before=before,fault=fault,after=after,
             counts=[r['counts'] for r in observed],qualification_granted=False))
