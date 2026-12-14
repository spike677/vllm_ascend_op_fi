"""Shared controller, no automatic retry. Only use on a dedicated local trial server."""
import secrets,traceback

def first_failure(exc):
    root=exc
    seen=set()
    while root and id(root) not in seen:
        seen.add(id(root))
        cause=root.__cause__ or (None if root.__suppress_context__ else root.__context__)
        if cause is None:break
        root=cause
    stack=traceback.extract_tb(root.__traceback__)
    frame=stack[-1] if stack else None
    return dict(error=repr(exc),traceback=''.join(traceback.format_exception(exc)),
                first_operation=[frame.filename,frame.lineno,frame.name,frame.line] if frame else None)

from geometry import predict

def require(ok,reason):
    if not ok:raise RuntimeError(reason)

LOGITS='generic.logits.random'
TP='b3.row38.communication_quant.entry'

def run(call,save,generate,model,tp,ep,mode):
    expected=predict(model,tp,ep)
    session=secrets.token_hex(12)
    boots=None
    def barrier(op,state):
        nonlocal boots
        data=dict(op=op,session=session,mode=mode,model=model,boots=boots)
        raw=call('/collective_rpc',dict(method='trial',args=[data],timeout=120))
        save(mode+'-'+op,raw)
        rows=sorted(raw['results'],key=lambda r:r['rank'])
        require([r['rank'] for r in rows]==list(range(tp)),op+':RANKS')
        for r,g in zip(rows,expected):
            require(r.get('ok') is True,op+':REFUSED:'+str(r.get('error',''))[:500])
            require(r['session']==session and r['op']==op and r['state']==state,op+':UNKNOWN_STATE')
            require(r['geometry']==g and r['model']==model,op+':GEOMETRY:'+str(r['geometry']))
            require(r['inflight']==0 and r['pins']==(r['expected_pins'] if state=='armed' else 0),op+':AUDIT')
            if state=='armed':require(r['pins']>0,'NO_PINS')
        current=[r['boot'] for r in rows]
        require(all(current) and len(set(current))==tp and (boots is None or boots==current),op+':BOOT')
        boots=current
        return rows
    def drain():
        require(call('/pause?mode=wait&clear_cache=false',{})['status']=='paused','DRAIN')
    def resume():
        require(call('/resume',{})['status']=='resumed','RESUME')
    before=generate(mode+'-baseline')
    drain()
    barrier('identity','idle')
    barrier('arm','armed')
    resume()
    try:
        fault=generate(mode+'-fault')
    finally:
        drain()
        observed=barrier('disarm','detached')
        barrier('clean','idle')
        final=barrier('verify','idle')
        resume()
    after=generate(mode+'-restored')
    call('/health')
    result=dict(mode=mode,model=model,tp=tp,ep=ep,before=before,fault=fault,after=after,
                geometry=[r['geometry'] for r in final],events=[r['counts'] for r in observed],
                qualification_granted=False)
    save(mode+'-result',result)
    require(before==after,'RECOVERY_DRIFT')
    for r in observed:
        c=r['counts']
        require(c['writes']==c['reads']>0 and c['changed']>0 and not c['failures'],mode+':CONSUMPTION:'+str(c))
    require(len({r['counts']['reads'] for r in observed})==1,'RANK_DIVERGENCE')
    return result

class Session:
    """The same transition checks run inside each CPU process and each Worker."""
    def __init__(self,rank,model,geometry,adapter):
        self.rank,self.model,self.geometry,self.adapter=rank,model,geometry,adapter
        self.boot=secrets.token_hex(16)
        self.state,self.owner,self.mode='idle',None,None

    def handle(self,d):
        op,owner,mode=d['op'],d['session'],d['mode']
        a=self.adapter
        try:
            require(d['model']==self.model and owner and a.inflight==0,'MODEL_OR_BUSY')
            if op!='identity':
                require(d['boots'][self.rank]==self.boot,'IDENTITY_CHANGED')
            if op in ('identity','verify','arm'):
                require(self.state=='idle' and not self.owner and not a.pins,'BUSY')
                if op=='arm':
                    self.owner,self.mode=owner,mode
                    a.arm(mode)
                    self.state='armed'
            else:
                require(self.owner==owner and self.mode==mode,'OWNER')
                if op=='disarm' and self.state=='armed':
                    a.disarm()
                    self.state='detached'
                elif op=='clean' and self.state=='detached':
                    a.clean()
                    self.state,self.owner,self.mode='idle',None,None
                else:raise RuntimeError('ORDER')
            return dict(ok=True,rank=self.rank,boot=self.boot,session=owner,op=op,
                        state=self.state,model=self.model,geometry=self.geometry,
                        inflight=a.inflight,pins=len(a.pins),expected_pins=a.expected_pins,
                        counts=dict(a.counts),detail=a.detail)
        except Exception as exc:
            return dict(ok=False,rank=self.rank,state='unknown',**first_failure(exc))
