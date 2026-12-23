"""Bounded, single-response EP receipts. No service, device or additional command."""
import asyncio
from contextlib import ExitStack
from copy import deepcopy
import io
import json
import random
import unittest
from unittest.mock import AsyncMock,Mock,patch

from dcatpfi_tools import service_socket as server,service_ep_wire as wire
from fault_injection.b3 import service_expert_layers as layers,service_expert_pages as pages


def payload(kind):
    """Use the actual encoder under small limits, with distinct bytes per layer."""
    paths=['layer.'+str(i) for i in range(4)]
    rng=random.Random(1701)
    rows=[]
    for rank in (15,7,19,11):
        visits=[[dict(step=1,frame={},frame_hash='f',returned=2,extent=2,
                      edges={'step_bytes':rng.randbytes(160).hex()})]for _ in paths]
        fields=layers.encode_layers('epoch',rank,paths,visits,columns=True)
        report=dict(paths=paths,**fields,steps=1,completed_steps=1,epoch='epoch',
                    column_returns=dict.fromkeys(paths,dict(steps=1)),
                    pending_join=False,first_failure=None,recovery_required=False)
        rows.append(dict(rank=rank,boot=str(rank),ok=True,value=dict(report=report)))
    if kind=='status':
        return dict(exit_code=0,identity=[dict(rank=r['rank']) for r in rows],ranks=rows)
    prepared=[]
    for row in rows:
        row['final']=row.pop('value')['report']
        report=deepcopy(row['final'])
        report['frame_source']=layers.PREFIX_SOURCE
        for frame in report['frames']:
            del frame['data']
        prepared.append(dict(report=report,rank=row['rank'],boot=row['boot']))
    return dict(exit_code=0,outcome='applied',recovery_proven=True,
                evidence=dict(applied=rows,prepared_workers=prepared))


class Transfer(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        for mod,key in ((pages,'PAGE_BYTES'),(wire,'PAGE_BYTES'),(layers,'WIRE_PER_WORKER')):
            stack.enter_context(patch.object(mod,key,850))

    def test_encodes_real_layers_with_unchanged_raw_limit(self):
        rep=payload('status')['ranks'][0]['value']['report']
        frames=rep['frames']
        self.assertTrue(len(rep['column_pages'])>=2)
        self.assertEqual(len(layers.decode_layers(rep,15,rep['paths'])),4)
        with self.assertRaisesRegex(ValueError,'EP_LAYER_BUDGET'):
            layers.bounds(frames)
        with patch.object(layers,'RAW_PER_WORKER',120):
            with self.assertRaisesRegex(ValueError,'EP_LAYER_BUDGET'):
                layers.decode_layers(rep,15,rep['paths'])
        with self.assertRaisesRegex(ValueError,'EP_PAGE_ORDER'):
            layers.bounds(frames,column_pages=[2,1])
        with self.assertRaisesRegex(ValueError,'EP_PAGE_BUDGET'):
            pages.partition([{'data':'x'*849}]*(pages.MAX_PAGES+1))
        with patch.object(pages,'MAX_WIRE',900),self.assertRaisesRegex(ValueError,'EP_PAGE_BUDGET'):
            pages.partition([{'data':'x'*475}]*2)

    def test_integrity(self):
        for action in ('clean','status'):
            result=payload(action)
            head,*parts=wire.segments(action,wire._json(result),server.MAX_RESPONSE)
            data=b''.join(parts)
            self.assertTrue(all(len(p)<=850 for p in parts))
            self.assertEqual(wire.read_pages(io.BytesIO(data),action,json.loads(head),server.MAX_RESPONSE),result)
            for name,body in (('short',data[:-1]),('reordered',b''.join(parts[::-1])),
                              ('corrupt',bytes([data[0]^1])+data[1:]),('duplicate',parts[0]+data)):
                with self.subTest(case=name),self.assertRaisesRegex(ValueError,'INCOMPLETE_REPLY'):
                    wire.read_pages(io.BytesIO(body),action,json.loads(head),server.MAX_RESPONSE)
            for change in ('action','oversize','manifest','rank'):
                header=json.loads(head)
                if change=='action':
                    header['action']='enable'
                elif change=='oversize':
                    header['lengths'][-1][0]=851
                elif change=='manifest':
                    header['lengths'].pop()
                else:
                    wire._reports(action,header['receipt'])[1]['epoch']='different'
                with self.assertRaisesRegex(ValueError,'INCOMPLETE_REPLY'):
                    wire.read_pages(io.BytesIO(data),action,header,server.MAX_RESPONSE)

    def test_fail_closed(self):
        for case in ('unverified','member','before','bad_scope','joined','unknown'):
            result=payload('clean')
            rows=result['evidence']['applied']
            if case=='unverified':
                result['recovery_proven']=False
            elif case=='member':
                rows.pop()
            elif case=='before':
                result['evidence']['prepared_workers'][1]['boot']='other'
            elif case=='bad_scope':
                rows[2]['final'].pop('column_returns')
            elif case=='joined':
                rows[0]['final']['pending_join']=True
            else:
                result['status_unknown']=True
            with self.assertRaises((ValueError,KeyError)):
                wire.segments('clean',wire._json(result),server.MAX_RESPONSE)

    def test_one_operation(self):
        async def dispatch(action,value,paired,limit):
            ctl=Mock(pair=('q4',2) if paired else None,ep_layers=True,model_release=None,route_names=())
            ctl.command=AsyncMock(return_value=value)
            srv=server.LocalControl(ctl)
            inp=asyncio.StreamReader()
            inp.feed_data(wire._json(dict(action=action,payload={})))
            inp.feed_eof()
            out=Mock(drain=AsyncMock())
            with patch.object(server,'MAX_RESPONSE',limit):
                await srv.handle(inp,out)
            ctl.command.assert_awaited_once_with(action,{})
            self.assertFalse(srv.handlers)
            out.close.assert_called_once_with()
            return [call.args[0] for call in out.write.call_args_list]

        for action in ('clean','status'):
            item=payload(action)
            full=wire._json(item)
            head,*_=wire.segments(action,full,server.MAX_RESPONSE)
            limit=len(head)+7
            self.assertLess(limit,len(full))
            msgs=asyncio.run(dispatch(action,item,True,limit))
            self.assertTrue(all(0<len(m)<=limit for m in msgs))
            self.assertEqual(len(msgs),1+len(json.loads(head)['lengths']))
            wire_buffer=io.BytesIO(b''.join(msgs))
            connection=Mock()
            connection.makefile.return_value=wire_buffer
            ctx=Mock()
            ctx.__enter__=Mock(return_value=connection)
            ctx.__exit__=Mock(return_value=False)
            path=Mock()
            path.lstat.return_value=Mock(st_uid=42,st_mode=0o140600)
            with patch.object(server.socket,'AF_UNIX',1,create=True), \
                    patch.object(server.socket,'socket',return_value=ctx),patch.object(server,'address',return_value=path), \
                    patch.object(server.os,'geteuid',return_value=42,create=True),patch.object(server,'MAX_RESPONSE',limit):
                back=server.call(action,{})
            self.assertEqual(back,item)
            connection.sendall.assert_called_once()
            refusal,=asyncio.run(dispatch(action,item,False,limit))
            self.assertEqual(json.loads(refusal)['code'],'SERVICE_RESPONSE_LIMIT_CHECK_STATUS')
            normal,=asyncio.run(dispatch(action,item,True,len(full)))
            self.assertEqual(normal,full)


def route_receipts(name,steps,*,counts=((22,),(22,)),checkpoints=None):
    """Real selector, dispatch, return and cross-column join on CPU. No device claim."""
    import threading
    from types import SimpleNamespace as NS
    import torch
    from fault_injection.b3.environment import fingerprint
    from test_ep_route_session import Session,Replay,OP,sources,Placement,local,route_packets,CONTRACTS

    class SharedReplay(Replay):
        """TP split/gather of shared operands and early SUM of routed outputs."""
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self.s.team.world_size=len(self.tp)
            self.s.moe=NS(_shared_gate_add_enabled=False,_plain_tail_add=True,
                _should_reduce_routed_before_combine=lambda:True,
                ascend_shared_experts=NS(moe_config=NS(tp_group=self.s.team),
                    parallel_mode=lambda:NS(name='SHARED_EXPERT_DATA_PARALLEL_ONLY'),weights_replicated=True),
                routed_experts=self.site.module,_fused_output_is_reduced=False,
                _megamoe_shared_expert_fused=False,routed_output_transform=None,routed_scaling_factor=1)

        def projection_output(self,fused,kw,out):
            if not fused:
                out[0].neg_()
            super().projection_output(fused,kw,out)

        def reduce(self,received):
            s=self.s
            def crop(**kwargs):
                result=self.call_op(s.scatter,lambda x,dim:received,kwargs['hidden_states'],0)
                return result[:self.local_rows]
            self.partial=self.call_op(s.finalize,crop,hidden_states=self.value,reduce_results=True)
            def gather(local,meta):
                result=self.call_op(s.shared_collect,lambda x,dim:torch.cat([x,x]),local,0)
                return result[:meta[0]]
            rows=self.local_rows
            shard=-torch.ones_like(self.partial[:(rows+1)//2])
            self.shared=self.call_op(s.shared_finalize,gather,shard,(rows,rows%2))

        def finish(self,total):
            s=self.s
            result=self.call_op(s.reduce_tp,lambda x:total,self.partial)
            joined=self.call_op(s.join,torch.add,self.shared,result)
            out=self.call_op(s.tail,lambda x:x,joined)
            s.finish(out)
            s._finish_stream()
            s.call=s.thread=None
            return s.report()

    owners,_,rows=sources(counts)
    placement=Placement.contiguous(epoch=OP,members=owners.ep,experts=256)
    owner='dcat-'+'b'*32
    key=[owners.service,owner,7,name]
    epoch=fingerprint([key,OP,placement.identity])
    workers=[SharedReplay(local(owners,i,rows,name),placement,epoch=epoch,bind_selector=True)
             for i in range(len(owners.members))]
    def join():
        return route_packets([w.s.report() for w in workers],placement,owners.members,k=8,
                             epoch=epoch,mode=CONTRACTS[name].mode,owners=owners,name=name)
    try:
        session=Session()
        for step in range(1,steps+1):
            for w in workers:
                w.calls=[]
                w.s.steps=step
                w.s.thread=threading.get_ident()
                w.s.local_tokens=w.frame
                if checkpoints is not None:
                    lengths=dict(zip(w.frames[w.group['engine']]['requests'],counts[w.group['engine']]))
                    w.s.local_tokens=tuple(None if t is None else
                        (*t[:2], t[2]+(step-1)*lengths[t[0]]) for t in w.frame)
                w.s.call=dict(frame=w.frames[w.group['engine']])
            session.forward(owners,workers)
            if checkpoints is not None and step in checkpoints:
                checkpoints[step]=[dict(w.s.report()['stream']) for w in workers]
        prepared=join()
    finally:
        for w in workers:
            w.s.detach()
    final=join()
    identities=[dict(rank=r,boot=b) for r,b in zip(owners.members,owners.boots,strict=True)]
    status=dict(exit_code=0,service=owners.service,identity=identities,
                active_key=dict(name=name,owner=owner,key=key),
                ranks=[dict(rank=x['rank'],ok=True,value=dict(owner=owner,recipe=dict(name=name),report=r))
                       for x,r in zip(identities,prepared,strict=True)])
    stamp=dict(service=owners.service,owner=owner,generation=key[2],action='disable')
    op='a'*32
    before=[dict(x,ok=True,binding=key,report=r) for x,r in zip(identities,prepared,strict=True)]
    end=[dict(x,**stamp,operation=op,name=name,ok=True) for x in identities]
    applied=[dict(x,stage='applied',final=r) for x,r in zip(end,final,strict=True)]
    clean=dict(exit_code=0,outcome='applied',active_key=None,recovery_proven=True,
               ranks=[dict(x,stage='verify') for x in end],
               evidence=dict(stamp=stamp,operation=op,profile='exclusive-q4',name=name,
                             prepared_workers=before,applied=applied))
    return status,clean


class RouteTransfer(unittest.TestCase):
    def send(self,action,value,limit,**flags):
        async def once():
            attrs=dict(pair=('q4',2),ep_layers=False,ep_routing=True,resident=False,model_release=None,route_names=())
            attrs.update(flags)
            ctl=Mock(command=AsyncMock(return_value=value),**attrs)
            inp=asyncio.StreamReader()
            inp.feed_data(wire._json(dict(action=action,payload={})))
            inp.feed_eof()
            out=Mock(drain=AsyncMock())
            with patch.object(server,'MAX_RESPONSE',limit):
                await server.LocalControl(ctl).handle(inp,out)
            ctl.command.assert_awaited_once_with(action,{})
            return [c.args[0] for c in out.write.call_args_list]
        return asyncio.run(once())

    def receive(self,action,msgs,limit):
        sock=Mock()
        sock.makefile.return_value=io.BytesIO(b''.join(msgs))
        ctx=Mock(__enter__=Mock(return_value=sock),__exit__=Mock(return_value=False))
        path=Mock()
        path.lstat.return_value=Mock(st_uid=42,st_mode=0o140600)
        with patch.object(server.socket,'AF_UNIX',1,create=True), \
                patch.object(server.socket,'socket',return_value=ctx),patch.object(server,'address',return_value=path), \
                patch.object(server.os,'geteuid',return_value=42,create=True),patch.object(server,'MAX_RESPONSE',limit):
            reply=server.call(action,{})
        sock.sendall.assert_called_once()
        return reply

    def test_route_clean_over_real_limit_and_status_round_trip(self):
        from fault_injection.b3.service_catalogue import OVERFLOW_NAME,ROUTING_NAME
        for name in (ROUTING_NAME,OVERFLOW_NAME):
            with self.subTest(name=name):
                # 93 * 2 * 22 = 4092 physical rows, just below the sample cap.
                status,clean=route_receipts(name,93)
                limit=server.MAX_RESPONSE
                for action,value in [('clean',clean),('status',status)]:
                    self.assertGreater(len(wire._json(value)),limit)
                    msgs=self.send(action,value,limit)
                    self.assertEqual(len(msgs),9 if action=='clean' else 5)
                    self.assertEqual(json.loads(msgs[0])['code'],wire.ROUTE_CODE)
                    self.assertTrue(all(0<len(page)<=wire.PAGE_BYTES for page in msgs[1:]))
                    self.assertEqual(wire._json(self.receive(action,msgs,limit)),wire._json(value))

    def test_long_idle_side_is_still_a_remote_consumer(self):
        from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
        from tools.service_validation import ep_route_review as review
        from test_ep_route_session import sources, Placement, OP
        self.transfers=[]
        busy=(4,4,3,3,2,2,2,2)
        for name,counts in ((OVERFLOW_NAME,(busy,())),(ROUTING_NAME,((),busy))):
            owners,_,_=sources(counts)
            layout=Placement.contiguous(epoch=OP,members=owners.ep,experts=256)
            checks=dict.fromkeys((93,94,96,97,98))
            status,clean=route_receipts(name,98,counts=counts,checkpoints=checks)
            for n,streams in checks.items():
                # 22 real rows x 2 physical engine slots, only one slot busy.
                self.assertEqual({s['completed'] for s in streams},{n})
                self.assertEqual({s['retained'] for s in streams},{93})
                self.assertEqual({s['physical_rows'] for s in streams},{44*n})
                self.assertEqual(sum(s['active_pairs'] for s in streams),22*n*8)
                self.assertEqual(sum(s['remote_to_idle'] for s in streams),22*n*4)
                self.assertEqual(sum(s['selector_reads'] for s in streams),4*n if name==ROUTING_NAME else 0)
                self.assertEqual(sum(s['hits'] for s in streams),4*n if name==ROUTING_NAME else n)
            reports=[r['value']['report'] for r in status['ranks']]
            after=[r['final'] for r in clean['evidence']['applied']]
            self.assertTrue(all(not r['sample_complete'] and not r['pending_join'] for r in reports))
            self.assertTrue(all(r['pins'] and not off['pins'] and off['idle']
                                and r['stream']==off['stream'] and off['attempts']==r['attempts']
                                for r,off in zip(reports,after,strict=True)))
            counts_by_rank=review._traffic(reports,owners,layout,8,prefix=True)
            self.assertEqual(sum(row[0] for row in counts_by_rank.values()),22*93*8)
            with self.assertRaisesRegex(ValueError,'EP_ROUTE_DESTINATION'):
                review._traffic(reports,owners,layout,8)
            pages=[]
            for action,value in (('status',status),('clean',clean)):
                msgs=self.send(action,value,server.MAX_RESPONSE)
                self.assertEqual(wire._json(self.receive(action,msgs,server.MAX_RESPONSE)),wire._json(value))
                pages.append(len(msgs))
            self.transfers.append(dict(internal=name,counts=counts,part_counts=pages,
                members=owners.members,ep=owners.ep,checkpoints=[dict(step=n,records=s[0]['retained'],
                actual=sum(x['active_pairs'] for x in s),remote=sum(x['remote_to_idle'] for x in s),
                hits=sum(x['hits'] for x in s)) for n,s in checks.items()]))

    def test_route_evidence_integrity_and_scope(self):
        from fault_injection.b3.service_catalogue import ROUTING_NAME
        status,clean=route_receipts(ROUTING_NAME,2)
        for action,value in [('status',status),('clean',clean)]:
            self.assertEqual(self.send(action,value,server.MAX_RESPONSE),[wire._json(value)])
            head,*parts=wire.segments(action,wire._json(value),server.MAX_RESPONSE,routing=True)
            limit=max(map(len,[head,*parts]))
            data=b''.join(parts)
            for other in (data[:-1],data[:-1]+b' ',b''.join(reversed(parts)),parts[0]+data,
                          data.replace(b'AllGather',b'OtherStep',1)):
                with self.assertRaisesRegex(ValueError,'INCOMPLETE_REPLY'):
                    wire.read_pages(io.BytesIO(other),action,json.loads(head),limit)
            for change in ('action','oversize','missing','hash'):
                header=json.loads(head)
                if change=='action':
                    header['action']='enable'
                elif change=='oversize':
                    header['lengths'][0]=wire.PAGE_BYTES+1
                elif change=='missing':
                    header['lengths'].pop()
                else:
                    header['sha256']='f'*64
                with self.assertRaisesRegex(ValueError,'INCOMPLETE_REPLY'):
                    wire.read_pages(io.BytesIO(data),action,header,limit)
            for flags in (dict(pair=('q4',1)),dict(ep_routing=False),dict(ep_layers=True)):
                refusal,=self.send(action,value,limit,**flags)
                self.assertEqual(json.loads(refusal)['code'],'SERVICE_RESPONSE_LIMIT_CHECK_STATUS')
        for change in ('scope','rank','ticket','bound','late','unproven','join','record'):
            result=deepcopy(clean)
            ev=result['evidence']
            after=ev['applied'][1]
            if change=='scope':
                ev['profile']='exclusive-v41'
            elif change=='rank':
                after['rank']=ev['applied'][0]['rank']
            elif change=='ticket':
                after['final']['ticket']='other'
            elif change=='bound':
                ev['prepared_workers'][2]['binding'][2]+=1
            elif change=='late':
                after['operation']='previous'
            elif change=='unproven':
                result['recovery_proven']=False
            elif change=='join':
                after['final']['pending_join']=True
            else:
                after['final']['records'][0]['operation']='other'
            with self.subTest(case=change),self.assertRaisesRegex(ValueError,'INCOMPLETE_REPLY'):
                wire.segments('clean',wire._json(result),server.MAX_RESPONSE,routing=True)
