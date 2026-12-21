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
    def __init__(self,h,placement,*,epoch=OP,bind_selector=False):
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
        s.epoch=epoch
        s.moe=NS(_shared_gate_add_enabled=False,_plain_tail_add=True,_should_reduce_routed_before_combine=lambda:False)
        s.thread=threading.get_ident()
        s.team=NS(ranks=h.tp,rank_in_group=h.tp.index(h.group['rank']))
        s.pages=NS(consume=lambda step,frame,extent:(h.frames,None,None),close=lambda:None)
        if bind_selector:
            router=h.site.module.router
            router._compute_routing=self.select
            s._bind(router,'_compute_routing',partial(s.observe,s.selector))
        with patch.dict(os.environ,DCAT_EP_DETAIL='acceptance'):
            s._start_streams()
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

    def select(self,hidden,logits,k):
        self.operand=logits
        a,b=logits.topk(k)
        return a.softmax(dim=1),b.int()

    def scores(self,*,gate,padded,column,gathered,selector,router):
        s=self.s
        def _compute_router_logits():
            return gate
        self.call_op(s.gate,_compute_router_logits)
        self.call_op(s.gather,lambda x,d:gathered,padded,0)
        if hasattr(router,'_compute_routing'):
            router._compute_routing(None,selector,8)
        else:
            self.call_op(s.selector,self.select,None,selector,8)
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
        s._finish_stream()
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

    def test_first_error_only_and_native_completion(self):
        owners,_,rows=sources(((),(1,4)))
        placement=Placement.contiguous(epoch=OP,members=owners.ep,experts=256)
        for returned in (False,True):
            s=Replay(local(owners,0,rows,OVERFLOW_NAME),placement).s
            s.steps=0
            calls=[]
            def op():
                calls.append(True)
                if not returned:
                    raise RuntimeError('native')
                return 17
            with patch.object(s,'source',side_effect=ValueError('EP_ROUTE_TEST')):
                if returned:
                    self.assertEqual(s.run(op),17)
                else:
                    with self.assertRaisesRegex(RuntimeError,'native'):
                        s.run(op)
            s.fail(ValueError('second'))
            raw=s.report()
            self.assertEqual(calls,[True])
            self.assertEqual(raw['first_failure'],'ValueError EP_ROUTE_TEST')
            self.assertEqual(raw['route_failure']['step'],1)
            self.assertTrue(raw['route_failure']['inactive'])
            self.assertIs(raw['route_failure']['forward_returned'],returned)
            self.assertEqual(raw['route_failure']['where'][0][:2],['service_ep_scale','run'])
            self.assertEqual(raw['attempts']['failed'],1)
            self.assertFalse(raw['records'] or raw['completed_steps'] or raw['attempts']['hits'])

    def forward(self,owners,workers):
        # Materialize the two DP reduce-scatter columns and two independent
        # TP sums from every participating CPU output, including the idle DP.
        parts={rank:execute(worker) for rank,worker in zip(owners.members,workers,strict=True)}
        for h in workers:
            e=h.group['engine']
            col=h.group['dp']
            h.reduce(sum(parts[rank] for rank in col).chunk(len(col))[e].clone())
        partials={rank:h.partial for rank,h in zip(owners.members,workers,strict=True)}
        return [h.finish(sum(partials[rank] for rank in h.tp)) for h in workers]

    def test_return_join_and_skew(self):
        for task in (OVERFLOW_NAME,ROUTING_NAME):
            owners,_,rows=sources(((),(1,4)))
            placement=Placement.contiguous(epoch=OP,members=owners.ep,experts=256)
            r=[Replay(local(owners,i,rows,task),placement) for i in range(4)]
            reports=self.forward(owners,r)
            def check():
                return route_packets(reports,placement,owners.members,k=8,epoch=OP,
                                     mode=CONTRACTS[task].mode,owners=owners,name=task)
            results=check()
            self.assertEqual(sum(x['active_pairs'] for x in results),40)
            self.assertEqual(sum(x['remote_to_idle'] for x in results),20)
            self.assertEqual(len(set(x['domain_sha256'] for x in results)),1)
            self.assertEqual(results[0]['domain_changes'],[4 if task==OVERFLOW_NAME else 5])
            self.assertEqual(sum(x['attempts']['hits'] for x in results),1 if task==OVERFLOW_NAME else 4)
            for row in results:
                self.assertEqual(row['selector_reads'],int(task==ROUTING_NAME))
                self.assertEqual(row['readers'],2*row['dispatch_steps']+row['selector_reads'])
            if task==ROUTING_NAME:
                altered=reports[-1]['stream']
                altered['selector_reads']=0
                with self.assertRaises(ValueError):
                    check()
                altered['selector_reads']=1
            reports[-1]['steps']=2
            with self.assertRaises(ValueError):
                check()

    def test_named_dcat_query_one_idle_engine_variable_requests(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as work, patch.dict(os.environ,
                DCAT_DEDICATED_TASK='q4-ep-routes',DCAT_DEDICATED_DP='isolated-q4-2x2',
                DCAT_B3_OPERATIONS=work):
            for task in (OVERFLOW_NAME,ROUTING_NAME):
                for counts in (((2,),()),((),(1,4)),((1,2,1,3,1,1,2,1),())):
                    with self.subTest(task=task,counts=counts):
                        self.query_active(task,counts)

    def query_active(self,task,counts):
        """Use a simulated active lease. Recompute all reader and return evidence on CPU."""
        import asyncio
        from contextlib import redirect_stdout
        from io import StringIO
        import json
        from pathlib import Path
        from dcatpfi_tools import b3_cli
        from dcatpfi_tools.b3_public_names import service_public_names
        from dcatpfi_tools.service_dedicated import PairedControl
        from fault_injection.b3.environment import fingerprint
        from fault_injection.b3.service_reader_bindings import grouped_readers
        owners,_,rows=sources(counts)
        layout=Placement.contiguous(epoch=OP,members=owners.ep,experts=256)
        owner='dcat-'+'b'*32
        key=[owners.service,owner,7,task]
        epoch=fingerprint([key,OP,layout.identity])
        workers=[Replay(local(owners,i,rows,task),layout,epoch=epoch,bind_selector=True)
                 for i in range(len(owners.members))]
        self.forward(owners,workers)
        ctrl=object.__new__(PairedControl)
        ctrl.owners,ctrl.members,ctrl.service,ctrl.layout=owners,owners.members,owners.service,layout
        ctrl.pair,ctrl.rehearsal,ctrl.topk=('q4',2),False,8
        ctrl.producers=ctrl.grouped=ctrl.ep_routing=ctrl.ep_temporary=True
        ctrl.lock=asyncio.Lock()
        ctrl.completed=0
        ctrl.gate=NS(inflight=0,quarantined=False,abort=lambda exc:setattr(ctrl.gate,'quarantined',True))
        path=workers[0].site.path
        ctrl.current=dict(site=path,owner=owner,key=key,name=task)
        ctrl.pinned=dict(site=path,readers=grouped_readers([True]))
        ctrl.identity=[dict(h.binding,runtime=dict(h.binding['runtime'],model_role='qkv')) for h in workers]
        ctrl.held=[dict(operation=OP,unmodified=dict(ticket=h.s.module.scope.ticket)) for h in workers]
        calls=[]
        async def rpc(stage):
            calls.append(stage)
            return [dict(rank=h.group['rank'],boot=h.binding['boot'],engine=h.group['engine'],
                         stage=stage,ok=True,run=owners.service,synchronized=True,trace=None,
                         binding=list(key),report=h.s.report()) for h in workers]
        ctrl.d=NS(rpc=rpc)
        public,=[name for name,meta in service_public_names().items() if meta['internal_name']==task]
        capture=StringIO()
        try:
            with redirect_stdout(capture):
                rc=b3_cli.main(['query',public],names={public},transport=lambda action,payload:
                               asyncio.run(ctrl.command(action,payload)))
            observed=json.loads(Path(capture.getvalue().split('JSON_FILE=')[-1].strip()).read_text(encoding='utf8'))
            self.assertEqual((rc,observed['exit_code']),(0,0),observed.get('code'))
            self.assertEqual(calls,['status'])
            self.assertEqual(observed['active_key'],ctrl.current)
            self.assertEqual(observed['ep_status_samples'],[[1]*len(workers)])
            self.assertEqual([x['rank'] for x in observed['ranks']],list(owners.members))
            self.assertFalse(ctrl.gate.quarantined or observed['qualification_granted'])
            records=[x['value']['report'] for x in observed['ranks']]
            lengths=list(map(sum,counts))
            tokens=sum(lengths)
            for record,h in zip(records,workers,strict=True):
                self.assertIsNone(record['first_failure'])
                self.assertFalse(record['pending_join'])
                engine=h.group['engine']
                sample,=record['records']
                self.assertEqual(sample['valid_by_engine'],lengths)
                self.assertEqual([v[:3] for v in sample['source'] if v is not None],
                                 [[fingerprint((engine,i)),0,4095+j]
                                  for i,n in enumerate(counts[engine]) for j in range(n)])
                self.assertEqual(record['stream']['local_tokens'],lengths[engine])
                self.assertEqual(record['remote_to_idle'],0 if lengths[engine] else record['active_pairs'])
                self.assertEqual(record['selector_reads'],int(task==ROUTING_NAME))
                self.assertEqual(record['attempts']['consumed'],record['attempts']['hits'])
            self.assertEqual(sum(r['active_pairs'] for r in records),tokens*ctrl.topk)
            self.assertEqual(sum(r['remote_to_idle'] for r in records),tokens*ctrl.topk//2)
            self.assertEqual(len({r['domain_sha256'] for r in records}),1)
            self.assertEqual(records[0]['domain_changes'],[tokens-1 if task==OVERFLOW_NAME else tokens])
        finally:
            for h in workers:
                h.s.detach()
                self.assertFalse(h.s.pins)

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

class RouteDescription(unittest.IsolatedAsyncioTestCase):
    async def test_list_show_query_keep_arguments(self):
        from dcatpfi_tools.service_control import Controller,site_recipe
        from fault_injection.b3.service_expert_binding import routing_reader,ROUTE_NAMES
        from fault_injection.b3.service_reader_bindings import grouped_readers
        from copy import deepcopy
        identities=[dict(rank=r,runtime=dict(model_role='qkv')) for r in (15,7,19,11)]
        members=tuple(x['rank'] for x in identities)
        p='model.layers.0.mlp.experts.routed_experts'
        readers=grouped_readers([True])
        def site(n):
            spec=CONTRACTS[n]
            dispatch=dict(readers=readers,routing_reader=routing_reader(spec),paths=[p],
                          filter=dict(module_glob='*.0.mlp.experts.routed_experts'),
                          adapter='w4a8_grouped.4',unit='route_score')
            group={str(r):dict(rank=r,site=p,role=spec.role.key,dispatch=deepcopy(dispatch)) for r in members}
            return dict(site=p,readers=readers,discovery=group)
        ctrl=NS(identity=identities,members=members,current=None,pinned=None,grouped=True,ep_routing=True,
                service='trial',gate=NS(inflight=0),completed=0)
        ctrl.environment=lambda n,s:Controller.environment(ctrl,n,s)
        ctrl.metadata=lambda x,n,s:Controller.metadata(ctrl,x,n,s)
        async def resolve(names):
            return {n:site(n) if n in ROUTE_NAMES else dict(reason='DEDICATED_TASK_ONLY') for n in names}
        async def rpc(stage):
            self.assertEqual(stage,'status')
            return [dict(rank=r,ok=True,binding=ctrl.current['key'],trace=None,report=dict(attempts={}))
                    for r in members]
        ctrl.resolve,ctrl.rpc=resolve,rpc
        listed=await Controller.inspect(ctrl,'list',{})
        for n,target in ((OVERFLOW_NAME,'probs'),(ROUTING_NAME,'router_logits')):
            shown=await Controller.inspect(ctrl,'inspect',dict(name=n))
            ctrl.current=dict(site=p,owner='a',name=n,key=['trial','a',3,n])
            ctrl.pinned=dict(site=p,readers=readers)
            live=await Controller.inspect(ctrl,'status',{})
            for a,b,c in zip(listed['ranks'],shown['ranks'],live['ranks'],strict=True):
                self.assertEqual(a['value']['recipes'][n],b['value'])
                recipe=b['value']['recipe']
                self.assertEqual(recipe,c['value']['recipe'])
                self.assertEqual(recipe['consumer'],'npu_moe_token_unpermute')
                self.assertEqual(recipe['routing_reader']['replacement'],target)
            for damage in ('missing','role','reader','selector'):
                record=site(n)
                last=record['discovery']['11']
                if damage=='missing':
                    del record['discovery']['11']
                elif damage=='role':
                    last['role']='projection'
                elif damage=='reader':
                    last['dispatch']['readers']['w2']='other'
                else:
                    last['dispatch']['routing_reader']['replacement']='other'
                with self.subTest(damage=damage),self.assertRaisesRegex(RuntimeError,'SERVICE_ROUTE_BINDING'):
                    site_recipe(ctrl,n,identities[0],record)
            with self.assertRaisesRegex(RuntimeError,'SERVICE_READER_SCOPE'):
                site_recipe(ctrl,n,identities[0],dict(ctrl.current))
            # The real close removes the generation before constructing its
            # reply. It must not resolve a fresh target after cleanup.
            import asyncio
            ctrl.gate.quarantined=False
            ctrl.generation=3
            ctrl.prefix=True
            ctrl.timeout=10
            ctrl.lock=asyncio.Lock()
            closed=[]
            async def close(ctx,variant,evidence,start):
                self.assertEqual(ctx.action,'disable')
                self.assertNotIn('discovery',evidence)
                self.assertEqual(evidence['readers'],readers)
                closed.append(variant)
                ctrl.current=ctrl.pinned=None
                return dict(exit_code=0,outcome='applied',recovery_proven=True)
            ctrl.switch=close
            expected=deepcopy(ctrl.current)
            stale=await Controller.command(ctrl,'clean',dict(expected=dict(expected,owner='stale')))
            self.assertEqual(stale['code'],'SERVICE_CLEAN_GENERATION_MISMATCH')
            disabled=await Controller.command(ctrl,'clean',dict(expected=expected))
            self.assertEqual(closed,[n])
            self.assertIsNone(ctrl.current)
            self.assertEqual(disabled['environment'],ctrl.environment(n,site(n)))
            self.assertTrue(disabled['recovery_proven'])
