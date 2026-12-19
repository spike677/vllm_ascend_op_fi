"""Exercise the actual single-call adapter on CPU. No fake device qualification."""
from functools import partial
import os
from types import SimpleNamespace as NS
import threading
import unittest
from unittest.mock import patch

import torch
from dcatpfi_tools import service_dedicated_worker as worker
from dcatpfi_tools.service_ep_route import route_packets
from dcatpfi_tools.service_ep_route_call import RouteSession
from fault_injection.b3.service_catalogue import CONTRACTS, OVERFLOW_NAME, ROUTING_NAME
from fault_injection.b3.service_expert_ownership import Placement
from tools.service_validation.q4_schedule_review import sources
from test_gather_route import local,execute,OP


class Replay:
    """Feed independent operands to the same before/after calls as vLLM."""
    def __init__(self,h,placement):
        self.__dict__.update(h.__dict__)
        self.real=h
        self.calls=[]
        self.site.path='model.layers.0.mlp.experts.routed_experts'
        task=h.record['name']
        pin=NS(check_live=lambda m,p:None)
        cache=NS(pins={('experts',0):pin},model=object(),prefix='model.layers')
        inv=NS(cache=cache,runner=object(),ops=object(),identity=h.binding,placement=placement,
               targets={},layers=(h.site,))
        target=NS(inventory=inv,scope=NS(name=task,ticket=str(h.group['rank'])))
        inv.targets[task]=target
        s=self.s=RouteSession(inv.runner,target,inv.ops,CONTRACTS[task],measure=False)
        s.steps=1
        s.extra=h.context
        s.epoch=OP
        s.moe=NS(_shared_gate_add_enabled=False,_plain_tail_add=True,_should_reduce_routed_before_combine=lambda:False)
        s.thread=threading.get_ident()
        s.team=NS(ranks=h.tp,rank_in_group=h.tp.index(h.group['rank']))
        s.pages=NS(consume=lambda step,frame,extent:(h.frames,None,None))
        s.local_tokens=h.frame
        s.call=dict(frame=h.frames[h.group['engine']])

    def call_op(self,fn,base,*args,**kw):
        def capture(*args,**kw):
            self.calls.append(fn)
            return base(*args,**kw)
        capture.__name__=base.__name__
        before=self.calls.count(fn)
        out=self.s.observe(fn,capture,*args,**kw)
        if self.calls.count(fn)!=before+1 or self.s.first_failure:
            raise ValueError(self.s.first_failure or 'DUPLICATE')
        return out

    def scores(self,*,gate,padded,column,gathered,selector,router):
        s=self.s
        def _compute_router_logits():
            return gate
        self.call_op(s.gate,_compute_router_logits)
        self.call_op(s.gather,lambda x,d:gathered,padded,0)
        def select(hidden,logits,k):
            self.operand=logits
            a,b=logits.topk(k)
            return a.softmax(dim=1),b.int()
        self.call_op(s.selector,select,None,selector,8)
        return self.operand

    def selected(self,value,w,ids):
        assert self.s.call['route'].input is value

    def dispatch_output(self,d,packet,result):
        self.call_op(self.s.dispatch,lambda **kw:result,token_dispatch_input=packet)

    def projection_input(self,fused,kw):
        self.next=partial(self.s.gmm,fused)

    def projection_output(self,fused,kw,out):
        self.call_op(self.next,lambda **a:out,**kw)

    def combine_input(self,d,hidden,md):
        self.combine_kw=dict(hidden_states=hidden,combine_metadata=md)

    def probabilities(self,kw):
        s=self.s
        def merge(**kwargs):
            def unpermute(**kwargs):
                self.probs=kwargs['probs']
                tokens=kwargs['permuted_tokens'][kwargs['sorted_indices'].long()]
                return (tokens.reshape(2*self.extent,8,8)*self.probs[:,:,None]).sum(1)
            return self.call_op(s.unpermute,unpermute,**kw)
        self.back=self.call_op(s.combine,merge,**self.combine_kw)
        return self.probs

    def unpermuted(self,kw,out):
        torch.testing.assert_close(self.back,out,equal_nan=True)

    def combined(self,d,kw,out):
        torch.testing.assert_close(self.back,out,equal_nan=True)

    def before_scatter(self,column,value,dim):
        self.value=self.back

    def reduce(self,received):
        s=self.s
        def crop(**kwargs):
            result=self.call_op(s.scatter,lambda x,dim:received,kwargs['hidden_states'],0)
            return result[:self.local_rows]
        result=self.call_op(s.finalize,crop,hidden_states=self.value,reduce_results=True)
        self.partial=self.call_op(s.join,torch.add,torch.ones_like(result),result)

    def finish(self,total):
        s=self.s
        def tail(x):
            return self.call_op(s.reduce_tp,lambda value:total,x)
        out=self.call_op(s.tail,tail,self.partial)
        s.finish(out)
        s.call=s.thread=None
        return s.report()


class Session(unittest.TestCase):
    def test_authorized_scope_is_isolated(self):
        for dp,ok in [('isolated-q4-2x1',True),('isolated-q4-2x2',True),
                      ('isolated-v41-2x8',False),('',False)]:
            with patch.dict(os.environ,DCAT_DEDICATED_DP=dp,DCAT_DEDICATED_TASK='q4-ep-routes'):
                if ok:
                    self.assertEqual(worker.scope(),(OVERFLOW_NAME,ROUTING_NAME))
                else:
                    with self.assertRaises(ValueError):
                        worker.scope()

    def test_return_join_and_skew(self):
        for task in (OVERFLOW_NAME,ROUTING_NAME):
            owners,_,rows=sources(((),(1,4)))
            placement=Placement.contiguous(epoch=OP,members=owners.ep,experts=256)
            r=[Replay(local(owners,i,rows,task),placement) for i in range(4)]
            parts=[execute(h) for h in r]
            for i,h in enumerate(r):
                e,j=divmod(i,2)
                h.reduce((parts[j]+parts[j+2]).chunk(2)[e].clone())
            reports=[]
            for i,h in enumerate(r):
                n=2*(i//2)
                reports.append(h.finish(r[n].partial+r[n+1].partial))
            def check():
                return route_packets(reports,placement,owners.members,k=8,epoch=OP,
                                     mode=CONTRACTS[task].mode,owners=owners,name=task)
            results=check()
            self.assertEqual(sum(x['active_pairs'] for x in results),40)
            self.assertEqual(sum(x['remote_to_idle'] for x in results),20)
            self.assertEqual(len(set(x['domain_sha256'] for x in results)),1)
            self.assertEqual(results[0]['domain_changes'],[4 if task==OVERFLOW_NAME else 5])
            self.assertEqual(sum(x['attempts']['hits'] for x in results),1 if task==OVERFLOW_NAME else 4)
            reports[-1]['steps']=2
            with self.assertRaises(ValueError):
                check()

    def test_native_exception_and_bad_proof_do_not_replay(self):
        owners,_,rows=sources(((),(1,4)))
        placement=Placement.contiguous(epoch=OP,members=owners.ep,experts=256)
        x=Replay(local(owners,0,rows,OVERFLOW_NAME),placement)
        n=[]
        s=x.s
        def error(*args,**kw):
            n.append(1)
            raise RuntimeError('original')
        with self.assertRaisesRegex(RuntimeError,'original'):
            s.observe(s.unpermute,error)
        self.assertEqual(n,[1])
        self.assertTrue(s.first_failure)
        self.assertTrue(s.observe(s.unpermute,lambda:True))
