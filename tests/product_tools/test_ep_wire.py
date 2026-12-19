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
            ctl=Mock(pair=('q4',2) if paired else None,ep_layers=True)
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
