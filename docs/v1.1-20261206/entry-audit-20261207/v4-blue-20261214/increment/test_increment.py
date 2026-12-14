"""Use real controller and resolver, eight separate CPU processes and simulated device results."""
from pathlib import Path
import multiprocessing as mp,unittest,os,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'yellow-kit'))
from rules17 import plan,resolve,verify
from run17 import run
from geometry import predict

def worker(conn,i):
    while True:
        msg=conn.recv()
        if msg is None:return
        d,error=msg
        c=next(c for c in plan(d['model'])[0] if c['row']==d['row'])
        op=d['op']
        g=predict(d['model'],8,8)[i]
        site=resolve(c,[dict(c['rule'],layer=110,site='real.110'),dict(c['rule'],kind='other',layer=1)])
        idle=op not in ('arm','disarm')
        b=os.getpid()
        out=dict(rank=i,boot=b,op=op,geometry=g,session=d['session'],ok=True,target=site,idle=idle)
        if i==4 and op=='arm':
            if error=='refusal':out['ok']=False
            if error=='unknown':out['idle']=None
            if error=='site':out['target']['site']='other'
            if error=='boot':out['boot']=0
        if op=='disarm':
            owner=not (i and c['owners']=='vocab')
            out['counts']=dict(writes=int(owner),reads=int(owner),changed=int(owner),restored=True,
                non_owner=not owner,owned_tokens=[10,11,12],written_inf=True,original_finite=True,consumer_inf=True,
                bytes_check=[dict(bytes=10,before_sha256='a',restored_sha256='a')]*c.get('regions',0))
        conn.send(out)

class Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx=mp.get_context('spawn')
        pipes=[ctx.Pipe() for _ in range(8)]
        cls.peers=[x for x,_ in pipes]
        cls.workers=[ctx.Process(target=worker,args=(y,i)) for i,(_,y) in enumerate(pipes)]
        for p in cls.workers:p.start()
    @classmethod
    def tearDownClass(cls):
        for x in cls.peers:x.send(None)
        for p in cls.workers:p.join(8)
        assert all(p.exitcode==0 for p in cls.workers)
    def exercise(self,m,error):
        self.paused=False
        def call(path,data=None,timeout=None):
            if path=='/is_paused':return dict(is_paused=self.paused)
            if path.startswith('/pause'):
                self.paused=True
                return dict(status='paused')
            if path=='/resume':
                self.paused=False
                return dict(status='resumed')
            if path=='/v1/completions':
                self.assertFalse(self.paused)
                return dict(usage=dict(prompt_tokens=64,completion_tokens=1),choices=[dict(token_ids=[2])])
            if path=='/health':return {}
            self.assertTrue(self.paused)
            d=data['args'][0]
            for x in self.peers:x.send((d,error))
            rows=[x.recv() for x in self.peers]
            if d['op']=='arm':
                if error=='timeout':raise TimeoutError()
                if error=='missing':rows.pop()
            return dict(results=rows)
        results={}
        run(call,results.__setitem__,m,'dummy',8)
        self.assertEqual(len([k for k in results if k.endswith('-result')]),len(plan(m)[0]))
    def test_run(self):
        for m in ('v4','v41'):
            self.exercise(m,None)
            self.assertFalse(self.paused)
    def test_reject(self):
        for k in ('timeout','missing','unknown','refusal','site','boot'):
            with self.assertRaises((RuntimeError,TimeoutError)):self.exercise('v41',k)
            self.assertTrue(self.paused)
    def test_rule(self):
        c=plan('v41')[0][1]
        with self.assertRaises(RuntimeError):resolve(c,[dict(c['rule'],format=2)])
        fact=dict(c['rule'],layer=5)
        with self.assertRaises(RuntimeError):resolve(c,[fact,fact])
        self.assertEqual(resolve(c,[fact,dict(fact,layer=3)])['layer'],3)
if __name__=='__main__':unittest.main()
