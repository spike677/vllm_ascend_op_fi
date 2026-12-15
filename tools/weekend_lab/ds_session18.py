"""Single request, one site, all actual group members. Only advance after proven teardown."""
import secrets
import traceback
from rules17 import require,plan,verify
from routes18 import group,LEVELS,reconcile

def layout(rows):
    live=[w['runtime'] for w in rows]
    tp=group(live)
    for w,x in zip(rows,live):
        geo=w['geometry']
        require((w['rank'],w['pid'])==(x['rank'],x['pid']),'RANK_IDENTITY')
        require(all(x[k]==geo[k] for k in ('tp','ep','vocab','kv_heads')) and geo['experts'] in x['experts'],'SHARD_IDENTITY')
    for field,n in [('vocab','vocab_size'),('experts','n_routed_experts')]:
        intervals=sorted(w['geometry'][field] for w in rows)
        end=0
        for lo,hi in intervals:
            require(lo==end and hi>lo,'GAP_OR_OVERLAP:'+field)
            end=hi
        require(all(x['config'][n]==end for x in live),'SHARD_TOTAL:'+field)
    return tp

def run(call,save,model,served,world,selected=None,discovery=False):
    cases,pin=plan(model)
    boots=targets=members=geo=None
    if selected is not None:
        cases=[x for x in cases if x['row']==selected]
        require(len(cases)==1,'NOT_IN_PLAN')
    for ix,case in enumerate(cases):
        session=secrets.token_hex(16)
        prefix='row'+str(case['row'])+'-'
        targets=None
        def request(key):
            raw=call('/v1/completions',dict(model=served,**case['request']),600)
            save(prefix+key,raw)
            require(raw['usage']['prompt_tokens']==len(case['request']['prompt']) and raw['usage']['completion_tokens']==1,'SCOPE')
            choice,=raw['choices']
            token,=choice['token_ids']
            return token
        def paused():
            require(not call('/is_paused')['is_paused'],'EXTERNAL_PAUSE')
            require(call('/pause?mode=wait&clear_cache=false',{})['status']=='paused','DRAIN')
        def resume():require(call('/resume',{})['status']=='resumed','RESUME')
        def rpc(op,pre='',stage=None):
            nonlocal boots,targets,members,geo
            d=dict(model=model,sha=pin,op=op,session=session,stage=stage,row=case['row'],boots=boots,
                   members=members,targets=targets,inventory=(ix==0 and pre=='scan-'))
            reply=call('/collective_rpc',dict(method='incremental17',args=[d],timeout=180),205)
            save(prefix+pre+op,reply)
            rows=sorted(reply['results'],key=lambda r:r['rank'])
            ids=[x['rank'] for x in rows]
            require(len(set(ids))==len(ids)==world and (members is None or members==ids),'RANKS')
            members=ids
            for x in rows:
                require(x.get('ok') is True,str(x))
                require(x['session']==session and x['op']==op,'IDENTITY')
                require(x['idle']==(op in ('identity','clean','verify','untrace')),'STATE')
            if op=='identity':layout(rows)
            current=[x['geometry'] for x in rows]
            require(geo is None or current==geo,'SHARD_DRIFT')
            geo=current
            current=[x['boot'] for x in rows]
            require(len(set(current))==world and (boots is None or boots==current),'BOOT')
            boots=current
            if op in ('identity','arm','verify'):
                found=[x['target'] for x in rows]
                if op=='identity' and any(w['discovery']['route']==LEVELS[3] for w in rows):
                    require(pre=='scan-','BINDING_LOST')
                    return rows
                require(found==[found[0]]*world and (targets is None or found==targets),'DIVERGENCE')
                targets=found
            return rows
        paused()
        seen=rpc('identity','scan-')
        info=[dict(w['discovery'],rank=w['rank']) for w in seen]
        route=reconcile(info,members)
        save(prefix+'route',dict(route=route,version=info[0]['version']))
        resume()
        if discovery or route==LEVELS[3]:
            print('DISCOVERY',case['row'],route,flush=True)
            continue
        def one(tag,probe):
            def prefixed(op,pre='',stage=None):return rpc(op,tag+pre,stage)
            def generate(k):return request(tag+k)
            def store(k,val):save(prefix+tag+k[len(prefix):],val)
            if case['adapter']=='paired':
                from pair_protocol17 import paired_run
                paired_run(prefixed,generate,paused,resume,store,call,case,world,session,pin,model)
                return True
            before=generate('base')
            if before!=generate('repeat'):
                store(prefix+'blocked',dict(reason='UNSTABLE',writes=0))
                return False
            paused()
            prefixed('identity')
            if probe:
                prefixed('trace')
                resume()
                try:generate('observe')
                finally:
                    paused()
                    observer=prefixed('untrace')
                    prefixed('verify','observe-')
                if not all(x['trace']['seen']>0 and x['trace']['removed'] for x in observer):
                    resume()
                    store(prefix+'blocked',dict(reason='REQUEST_NOT_TRIGGERED',writes=0))
                    return False
            prefixed('arm')
            resume()
            try:fault=generate('fault')
            finally:
                paused()
                observed=prefixed('disarm')
                prefixed('clean')
                prefixed('verify')
                resume()
            after=generate('after')
            call('/health')
            require(after==before,'DRIFT')
            try:verify(observed,case,world)
            except (RuntimeError,AssertionError):
                if case['row'] in (2,12,21,38):raise
                store(prefix+'blocked',dict(reason='INCOMPLETE',error=traceback.format_exc()))
                return False
            store(prefix+'result',dict(model=model,row=case['row'],variant=case['variant'],site=targets[0],
                 request=case['request'],manifest=pin,before=before,fault=fault,after=after,
                 counts=[w['counts'] for w in observed],qualification_granted=False))
            return True
        if route==LEVELS[2] and not one('trial-',True):continue
        if one('',False):print(model,case['row'],case['variant'],route,targets[0],flush=True)
