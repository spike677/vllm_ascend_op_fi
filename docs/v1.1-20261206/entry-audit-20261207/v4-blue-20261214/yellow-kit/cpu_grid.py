"""Eight spawned processes. Only the transport, model and scheduler are simulated."""
import sys,os,multiprocessing as mp,time,json,hashlib
from pathlib import Path
from control import run, require, Session, LOGITS
from geometry import predict

class FakeModel:
    expected_pins=1
    inflight=0
    def __init__(self):
        self.pins=[]
        self.counts=dict(writes=0,reads=0,changed=0,failures=0)
        self.detail={'pid':os.getpid()}
    def arm(self,mode):
        self.pins.append(lambda n:n+1)
    def predict(self,n):
        if self.pins:
            n=self.pins[0](n)
            for k in ['writes','reads','changed']:self.counts[k]+=1
        return n
    def disarm(self):self.pins.clear()
    def clean(self):require(not self.pins,'PIN_LEAK')

def worker(conn,rank):
    while True:
        d=conn.recv()
        if d is None:return
        if 'new' in d:
            a=FakeModel()
            s=Session(rank,d['new'],predict(d['new'],8,d['ep'])[rank],a)
            conn.send(os.getpid())
        elif 'predict' in d:conn.send(a.predict(42))
        elif rank==5 and d.get('op')=='arm' and d['scenario']=='refuse':
            conn.send(dict(rank=rank,ok=False,error='SINGLE_RANK'))
        elif rank==5 and d.get('op')=='arm' and d['scenario']=='timeout':
            continue # real missing RPC reply, parent expires poll
        else:
            r=s.handle(d)
            if rank==5 and d['op']=='disarm' and d['scenario']=='unknown':r['state']='unknown'
            if rank==5 and d['op']=='verify' and d['scenario']=='identity':r['boot']='changed'
            conn.send(r)

def test(pipes,model,ep,scenario,expect):
    def exchange(d,seconds=4):
        for p in pipes:p.send(d)
        rows=[]
        for p in pipes:
            if not p.poll(seconds):continue
            rows.append(p.recv())
        if len(rows)!=8:raise TimeoutError("TIMEOUT")
        return rows
    ids=exchange(dict(new=model,ep=ep),30)
    require(len(set(ids))==8,'PROCESSES')
    paused=False
    history=[]
    def call(path,d=None):
        nonlocal paused
        if path.startswith('/pause?'):
            require(not paused,'DOUBLE_DRAIN')
            paused=True;history.append('drain')
            return dict(status='paused')
        if path=='/resume':
            require(paused,'NOT_PAUSED')
            paused=False;history.append('resume')
            return dict(status='resumed')
        if path=='/health':
            require(not paused,'SERVICE_PAUSED')
            return {}
        require(paused and d['method']=='trial','RPC_WITHOUT_DRAIN')
        req=d['args'][0]
        history.append(req['op'])
        rows=exchange(dict(req,scenario=scenario),.35 if scenario=='timeout' else 4)
        if scenario=='missing' and req['op']=='identity':rows.pop()
        return dict(results=rows[::-1])
    def generate(label):
        require(not paused,'GENERATE_DURING_PAUSE')
        return exchange({'predict':label})
    try:
        result=run(call,lambda *args:None,generate,model,8,ep,LOGITS)
        require(result['fault']==[43]*8 and result['after']==[42]*8,'CPU_READ')
        require(history==['drain','identity','arm','resume','drain','disarm','clean','verify','resume'],'ORDER')
        actual='OK'
    except (RuntimeError,TimeoutError) as e:actual=str(e)
    require(actual==expect and paused==(expect!='OK'),actual+' '+expect)
    return dict(model=model,ep=ep,tp=8,scenario=scenario,outcome=actual,paused=paused,pids=ids,history=history)

if __name__=='__main__':
    ctx=mp.get_context('spawn')
    pairs=[ctx.Pipe() for _ in range(8)]
    procs=[ctx.Process(target=worker,args=(b,i)) for i,(_,b) in enumerate(pairs)]
    for p in procs:p.start()
    try:
        results=[test([a for a,b in pairs],model,ep,s,e) for model in ['v4','v41'] for ep in (1,8)
                 for s,e in dict(ok='OK',missing='identity:RANKS',refuse='arm:REFUSED:SINGLE_RANK',
                                 timeout='TIMEOUT',unknown='disarm:UNKNOWN_STATE',identity='verify:BOOT').items()]
    finally:
        for a,b in pairs:a.send(None)
        for p in procs:p.join(15)
    require(all(p.exitcode==0 for p in procs),'PROCESS_EXIT')
    proof={k:hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
           for k in ('control.py','geometry.py','cpu_grid.py')}
    Path(sys.argv[1]).write_bytes((json.dumps(dict(scripts=proof,cases=results),indent=2)+'\n').encode())
    print('PASS',len(results),proof)
