import copy,types,unittest
import torch
from fault_injection.b3.acceptance_trace import AcceptanceTrace
from fault_injection.b3.group import Group
from demoncat.runtime.vllm_ascend.worker_extension.b3_extension import B3Extension
from trace_collect import collect
from acceptance_extract import extract


class Worker(B3Extension):
    def __init__(self,rank,members,count):
        trace=AcceptanceTrace(mode='acceptance',rank=rank,owner='o',generation=3,recipe_sha256='a'*64)
        self.r=types.SimpleNamespace(rank=rank,group=Group(members,members.index(rank)),acceptance_trace=trace,audit=lambda:{})
        for i in range(count):
            x=torch.ones(1);e=trace.begin(site='s',frame=i,request_ids=['r'],eligible=True)
            trace.prepare(e,x,x*2,x*2);trace.applied(e);trace.consumed(e,'real_reader');trace.restored(e,x,boundary='standard')
    def _b3_runtime(self):return self.r


class CollectionTests(unittest.TestCase):
    def test_extraction_binds_enable_mode_owner_recipe_and_boot(self):
        workers,ids,rpc=self.setup_group()
        enabled=dict(exit_code=0,mode='acceptance',ranks=[dict(ok=True,rank=w.r.rank,
            contract=dict(mode='acceptance',boot_id='boot-'+str(w.r.rank),recipe_sha256='a'*64),
            value=dict(w.r.acceptance_trace.identity,acceptance_trace=w.r.acceptance_trace.summary(),recipe={'kind':'transient','handler':'zero'})) for w in workers])
        good=extract(enabled,members=tuple(ids),rpc=rpc,save=lambda *args:None)
        self.assertEqual(good['review']['status'],'GROUP_TRACES_VERIFIED')
        for change in ('mode','owner','boot','recipe'):
            bad=copy.deepcopy(enabled)
            if change=='mode':bad['mode']='daily'
            elif change=='owner':bad['ranks'][0]['value']['owner']='stale'
            elif change=='boot':bad['ranks'][0]['contract'].pop('boot_id')
            else:bad['ranks'][0]['value']['recipe']={'kind':'kv','handler':'misdirect'}
            with self.assertRaises(ValueError):extract(bad,members=tuple(ids),rpc=rpc,save=lambda *args:None)

    def setup_group(self):
        members=(8,10,12,14);workers=[Worker(r,members,n) for r,n in zip(members,(1,129,257,3))]
        identities={w.r.rank:w.r.acceptance_trace.identity for w in workers}
        def rpc(action,payload):
            rows=[w.demoncat_b3(action,payload) for w in workers]
            return dict(exit_code=0 if all(r['ok'] for r in rows) else 4,ranks=rows)
        return workers,identities,rpc

    def test_unequal_four_rank_pages_and_exact_eof(self):
        workers,ids,rpc=self.setup_group();saved=[]
        result=collect(rpc,lambda *args:saved.append(copy.deepcopy(args)),expected_identities=ids)
        self.assertEqual(result['rpc_calls'],3);self.assertFalse(result['qualification_granted'])
        self.assertEqual([len(result['pages'][r]) for r in ids],[1,2,3,1])
        self.assertEqual(saved[-1][1]['cursors'],{'8':1,'10':129,'12':256,'14':3})
        self.assertEqual([len(w.r.acceptance_trace.events) for w in workers],[1,129,257,3])

    def test_bad_group_cursors_refused_without_modifying_evidence(self):
        workers,ids,rpc=self.setup_group()
        for cursors in ({'8':0},{'8':False,'10':0,'12':0,'14':0},{'8':0,'10':0,'12':0,'16':0}):
            response=rpc('acceptance_trace',dict(cursors=cursors,limit=128))
            self.assertEqual(response['exit_code'],4)
            self.assertTrue(all('GROUP_CURSORS' in r['code'] for r in response['ranks']))
        self.assertEqual(len(workers[0].r.acceptance_trace.events),1)

    def test_missing_rank_changed_identity_and_budget_fail_preserve_reply(self):
        for failure in ('rank','identity','bytes','calls'):
            workers,ids,base=self.setup_group();saved=[]
            def rpc(a,p):
                result=base(a,p)
                if failure=='rank':result['ranks'].pop()
                if failure=='identity':result['ranks'][0]['value']=copy.deepcopy(result['ranks'][0]['value']);result['ranks'][0]['value']['identity']['owner']='other'
                return result
            kwargs={'max_bytes':1} if failure=='bytes' else {'max_calls':1} if failure=='calls' else {}
            with self.assertRaises(ValueError):collect(rpc,lambda *args:saved.append(args),expected_identities=ids,**kwargs)
            self.assertGreater(len(saved),0)
