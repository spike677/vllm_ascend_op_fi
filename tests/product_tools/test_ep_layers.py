"""Signed dispatch evidence must survive the real CLI size limit."""
import base64
from copy import deepcopy
import unittest
from unittest.mock import patch

from fault_injection.b3 import service_expert_layers as layers


class Frames(unittest.TestCase):
    paths = ('layer.a', 'layer.b')
    epoch = '3'*64

    def visit(self, step, layer):
        return dict(step=step, frame=dict(total=2, dummy=False), extent=2, frame_hash='f'*64,
                    returned=2, ids=[[0,1],[1,0]], expanded=[-1,2,3,-2], served=layer)

    def sample(self, n):
        visits = [[self.visit(i+1, p) for i in range(n)] for p in self.paths]
        return dict(epoch=self.epoch, steps=n, completed_steps=n,
                    **layers.encode_layers(self.epoch, 4, self.paths, visits))

    def test_roundtrip(self):
        result = self.sample(2)
        later = self.sample(3)
        self.assertEqual(result['records'], later['records'][:2])
        self.assertEqual(layers.decode_layers(result, 4, self.paths)[1][1],
                         self.visit(2, 'layer.b'))
        self.assertEqual(layers.decode_layers(self.sample(0), 4, self.paths), [[], []])

    def test_signature_budget_and_order(self):
        for field in ('size','trailing','rank','sha','epoch','raw','order','columns','drop',
                      'bytes','repeat','short','earlier','incomplete','wrong_path'):
            r = self.sample(2)
            rank = 4
            paths = self.paths
            q = r['frames'][0]
            if field == 'size':
                q['size'] -= 1
            elif field == 'trailing':
                q['data'] = base64.b64encode(base64.b64decode(q['data'])+b'x').decode()
            elif field == 'rank':
                rank = 5
            elif field == 'sha':
                q['sha256'] = '0'*64
            elif field == 'epoch':
                r['epoch'] = '4'*64
            elif field == 'raw':
                q['size'] = layers.RAW_PER_LAYER+1
            elif field == 'order':
                r['frames'].reverse()
            elif field == 'columns':
                r['frames'][0] = deepcopy(r['frames'][1])
            elif field == 'drop':
                r['frames'].pop()
            elif field == 'bytes':
                q['data'] = '!not-data!'
            elif field == 'repeat':
                r['records'][1] = r['records'][0]
            elif field == 'short':
                q['data'] = q['data'][:-4]
            elif field == 'earlier':
                r['records'].reverse()
            elif field == 'incomplete':
                r['completed_steps'] -= 1
            else:
                paths = ('layer.c', self.paths[1])
            with self.subTest(field=field), self.assertRaises(ValueError):
                layers.decode_layers(r,rank,paths)

    def test_aggregate_budget_and_alignment(self):
        for cap in ('WIRE_PER_WORKER','RAW_PER_WORKER'):
            with patch.object(layers, cap, 1), self.assertRaisesRegex(ValueError,'BUDGET'):
                self.sample(1)
        for k in ('step','frame','extent','frame_hash','returned'):
            r = self.visit(1,'layer.b')
            r[k] = None
            with self.subTest(field=k), self.assertRaisesRegex(ValueError, 'BATCH'):
                layers.encode_layers(self.epoch, 4, self.paths, [[self.visit(1,'layer.a')], [r]])
        with self.assertRaises(ValueError):
            layers.encode_layers(self.epoch, 4, self.paths, [[self.visit(1,'layer.a')], []])


class JoinedLayers(unittest.TestCase):
    paths = ('first','second')
    def proof(self, *, missing=False, corrupt=False):
        from test_ep_temporary import sample
        reports, layout = sample()
        for worker, rank in zip(reports,layout.members):
            calls = [deepcopy(worker['records']) for _ in self.paths]
            # Nothing changes at one site, even though the peer owns a real route.
            for read in calls[1][0]['reads']:
                read['changed'] = 0
            if corrupt and rank == layout.members[1]:
                calls[1][0]['slots'] = calls[1][0]['owners']
            worker.update(paths=list(self.paths),
                          **layers.encode_layers(worker['epoch'],rank,self.paths,calls))
        if missing:
            reports.pop()
        return layers.layer_packets(reports,layout,layout.members,k=2,epoch='a'*64,
                                    mode='transfer',paths=self.paths)

    def test_peer_owned_and_unchanged_layer(self):
        left, right = self.proof()
        self.assertEqual(left['readers'],4)
        self.assertEqual(left['remote_to_idle'],2)
        self.assertEqual(right['remote_to_idle'],0)
        self.assertEqual(left['attempts']['hits'],1)
        self.assertEqual(left['by_path']['second']['attempts']['hits'],0)
        self.assertEqual(left['by_path']['first']['attempts']['hits'],1)

    def test_no_partial_join(self):
        with self.assertRaisesRegex(ValueError, 'MEMBERS'):
            self.proof(missing=True)
        with self.assertRaisesRegex(ValueError, 'DESTINATION'):
            self.proof(corrupt=True)


class StackScope(unittest.TestCase):
    def test_composed_scope(self):
        import os
        from dcatpfi_tools import service_dedicated_worker as worker
        from fault_injection.b3.service_catalogue import CONTRACTS
        from fault_injection.b3.service_expert_binding import EP_ALL, FILTER
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-ep-stack',DCAT_DEDICATED_DP='isolated-q4-2x1'):
            self.assertTrue(worker.ep_layers() and worker.ep_packets() and worker.grouped())
            self.assertFalse(worker.snapshot_task())
            self.assertEqual(worker.scope(), EP_ALL)
            self.assertEqual(worker.projection_adapter().FILTER, FILTER)
            self.assertEqual(len(EP_ALL),7)
            self.assertFalse(any(CONTRACTS[n].persistent for n in EP_ALL))
            os.environ['DCAT_DEDICATED_DP']='isolated-q4-1x2'
            with self.assertRaisesRegex(ValueError,'EP_PRODUCER_SCOPE'):
                worker.scope()

    def test_schedule_shared_only_in_step(self):
        import tempfile
        from pathlib import Path
        from dcatpfi_tools.service_ep_temporary import StepPages
        from test_ep_frames import item
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            left,right=[StepPages(root,'0'*64,[12,4],i,4,capacity=32) for i in (12,4)]
            try:
                a,b=item(1,True),item(2)
                left.publish(1,a)
                right.publish(1,b)
                record=left.consume(1,a,2)
                self.assertEqual(record,right.consume(1,b,2))
                for i in range(39):
                    left.publish(1,deepcopy(a))
                    right.publish(1,deepcopy(b))
                    self.assertIs(record,left.consume(1,a,2))
                    self.assertEqual(record,right.consume(1,b,2))
                with self.assertRaisesRegex(ValueError,'SOURCE'):
                    left.publish(1,b)
                with self.assertRaisesRegex(ValueError,'EXTENT'):
                    left.consume(1,a,5)
                left.publish(2,b)
                right.publish(2,a)
                self.assertNotEqual(record,left.consume(2,b,2))
                self.assertEqual(right.consume(2,a,2)[1],[(0,0),(0,1),None,None])
                with self.assertRaisesRegex(ValueError,'SOURCE'):
                    left.publish(1,a)
            finally:
                right.close()
                left.close()
            self.assertEqual(list(root.iterdir()),[])

    def test_visit_order_and_record_ownership(self):
        from dcatpfi_tools.service_ep_temporary import LayerSession, PacketSession
        from types import SimpleNamespace
        obj=object.__new__(LayerSession)
        obj.active=False
        obj.first_failure=None
        obj.failures=obj.cursor=0
        obj.sites=[SimpleNamespace(layer=i) for i in range(2)]
        obj.tracks=[[],[]]
        obj.totals=[0,0]
        calls=[]
        def run(s,base,index):
            self.assertEqual(s.site.layer,index)
            self.assertIs(s.records,s.tracks[index])
            self.assertEqual(s.steps,len(s.tracks[index]))
            s.records.append(s.steps+1)
            s.total+=index+1
            return base(index)
        with patch.object(PacketSession,'run',run):
            for layer in [0,1,0,1]:
                obj.visit(layer,calls.append,layer)
            self.assertEqual(obj.totals,[2,4])
            self.assertEqual(obj.tracks,[[1,2],[1,2]])
            obj.visit(1,calls.append,1)
            obj.visit(0,calls.append,0)
            self.assertEqual(calls,[0,1,0,1,1,0])
            self.assertEqual(obj.failures,1)
            self.assertIn('EP_LAYER_ORDER',obj.first_failure)
            self.assertEqual(obj.tracks,[[1,2],[1,2]])

class CleanPrefix(unittest.TestCase):
    def history(self, rank, count, *, tail=True):
        paths=['a','b']
        visits=[[dict(step=i+1, frame=dict(dummy=tail and i>0), extent=1,
                      frame_hash='a'*64, returned=1, value=rank+j)
                 for i in range(count)] for j in range(len(paths))]
        return dict(ticket='scope', paths=paths, epoch='b'*64, steps=count, completed_steps=count,
                    readers=2, active_pairs=2, changed={'w13':1}, per_engine=[1,1],
                    from_peer=1, remote_to_idle=0, adjacent=0, experts_seen=[rank],
                    dispatch_steps=1, pins=0, first_failure=None,
                    **layers.encode_layers('b'*64,rank,paths,visits))

    def reply(self):
        prepared=[]
        applied=[]
        for rank in (0,1):
            row=dict(rank=rank,engine=rank,boot='boot'+str(rank),ok=True)
            prepared.append(dict(row,run='s',binding=['s','owner',7,'n'],report=self.history(rank,1)))
            applied.append(dict(row,service='s',generation=7,owner='owner',name='n',binding=None,
                                final=self.history(rank,2)))
        return dict(exit_code=0,recovery_proven=True,outcome='applied',
                    evidence=dict(prepared_workers=prepared,applied=applied))

    def test_wire_limit_and_lossless_prefix(self):
        from dcatpfi_tools.service_dedicated import stack_clean_response
        from dcatpfi_tools import service_socket
        import json
        raw=self.reply()
        original=deepcopy(raw)
        self.assertIs(stack_clean_response(raw),raw)
        size=len(json.dumps(raw,separators=(',',':')))
        with patch.object(service_socket,'MAX_RESPONSE',size+1):
            self.assertIs(stack_clean_response(raw),raw)
        with patch.object(service_socket,'MAX_RESPONSE',size):
            saved=stack_clean_response(raw)
        self.assertLess(len(json.dumps(saved,separators=(',',':'))),size)
        self.assertEqual(raw,original)
        ev=saved['evidence']
        self.assertEqual(raw['evidence']['applied'],ev['applied'])
        for i,(pre,end) in enumerate(zip(ev['prepared_workers'],ev['applied'],strict=True)):
            layers.check_prefix(pre['report'],end['final'],i,referenced=True)
            for field,value in [('size',1),('sha256','f'*64),('data','')]:
                ref=deepcopy(pre['report'])
                ref['frames'][0][field]=value
                with self.assertRaises(ValueError):
                    layers.check_prefix(ref,end['final'],i,referenced=True)

    def test_never_reference_other_generations_or_late_work(self):
        from dcatpfi_tools.service_dedicated import stack_clean_response
        with patch('dcatpfi_tools.service_socket.MAX_RESPONSE',1):
            for key in ('owner','epoch','extra','steps','digest','frame','readers',
                        'missing','duplicate','boot','rank','failed','error','truncated'):
                with self.subTest(key=key):
                    raw=self.reply()
                    ev=raw['evidence']
                    pre=ev['prepared_workers'][1]['report']
                    end=ev['applied'][1]
                    if key=='owner':
                        end['generation']+=1
                    elif key=='epoch':
                        pre['epoch']='a'*64
                    elif key=='extra':
                        end['final']=self.history(1,2,tail=False)
                    elif key=='steps':
                        pre['steps']=0
                    elif key=='digest':
                        pre['records'][0]='d'*64
                    elif key=='frame':
                        pre['frames'][0]['data']='!'
                    elif key=='readers':
                        end['final']['readers']+=1
                    elif key=='missing':
                        ev['applied'].pop()
                    elif key=='duplicate':
                        for a in ev.values():
                            a[1]=a[0]
                    elif key=='boot':
                        end['boot']='other'
                    elif key=='rank':
                        end['final']=self.history(0,2)
                    elif key=='failed':
                        end['final']['first_failure']='unproven'
                    elif key=='error':
                        raw['exit_code']=5
                    else:
                        pre['frames'].pop()
                    self.assertIs(stack_clean_response(raw),raw)

class RunningSteps(unittest.TestCase):
    @staticmethod
    def forward(steps, detail):
        from test_ep_temporary import sample
        from fault_injection.b3.service_expert_join import Stream
        from fault_injection.b3.service_dispatch_ops import checked_dispatch
        from fault_injection.b3.quant_squeeze import Span
        import torch
        reports, placement=sample()
        frames=[r['records'][0]['frame'] for r in reports]
        paths=['left','right']
        for i,(rank,r) in enumerate(zip(placement.members,reports,strict=True)):
            record,=r['records']
            tracks=[]
            states=[]
            for path in paths:
                ledger=Stream(rank,placement.members,placement,detail,generation=r['epoch'])
                ids=torch.tensor(record['ids'])
                plan=checked_dispatch(ids,ids,torch.tensor(record['expanded']),torch.tensor(record['sizes']),
                                      [Span('physical',0,len(ids))],experts=2,local_start=i)
                retained=[]
                for step in range(1,steps+1):
                    item=dict(record,step=step)
                    if ledger.complete(item,frames,plan,step):
                        retained.append(item)
                tracks.append(retained)
                states.append(ledger.snapshot())
            r.update(steps=steps, completed_steps=steps, paths=paths, stream=states,
                     **layers.encode_layers(r['epoch'],rank,paths,tracks))
        return reports,placement

    def test_more_than_256_steps_and_detail_cutoff(self):
        for detail in (False,True):
            reports,placement=self.forward(265,detail)
            def joined():
                return layers.layer_packets(reports,placement,placement.members,k=2,
                                            epoch='a'*64,mode='transfer',paths=['left','right'])
            a,b=joined()
            self.assertEqual(a['attempts']['hits'],530)
            self.assertEqual(a['remote_to_idle'],530)
            self.assertEqual(b['remote_to_idle'],0)
            self.assertEqual(a['retained_steps'],96 if detail else 0)
            self.assertFalse(a['sample_complete'])
            for r in (a,b):
                r.update(pins=0,ticket='demo')
                layers.check_prefix(r,r,placement.members[int(r is b)],referenced=False)
            for key in ('schedule','selection','transfer','rank','slots','generation','retained','hits'):
                old=reports[1]['stream'][0]
                reports[1]['stream'][0]=dict(old,**{key:0 if key!='retained' else 2})
                if key=='hits':
                    reports[1]['stream'][0][key]=266
                with self.assertRaises((ValueError,TypeError)):
                    joined()
                reports[1]['stream'][0]=old

    def test_wire_budget_on_only_one_worker_keeps_totals(self):
        from unittest.mock import patch
        from types import SimpleNamespace as Box
        reports,placement=self.forward(6,True)
        r=reports[0]
        rank=placement.members[0]
        tracks=layers.decode_layers(r,rank,r['paths'])
        streams=[Box(state=s,detail=True) for s in r['stream']]
        session=Box(tracks=tracks,streams=streams,paths=r['paths'],published=1,
                    epoch=r['epoch'],inv=Box(identity={'rank':rank}),
                    stream_report=lambda:dict(stream=[s.state for s in streams]))
        with patch.object(layers,'RAW_PER_LAYER',max(f['size'] for f in r['frames'])-1):
            layers.bounded_layers(session,r)
        self.assertEqual((r['detail_limit'],len(r['records'])),('EP_LAYER_RAW',1))
        self.assertFalse(any(s.detail for s in streams))
        def joined():
            return layers.layer_packets(reports,placement,placement.members,k=2,
                                        epoch='a'*64,mode='transfer',paths=['left','right'])
        a,b=joined()
        self.assertEqual((a['attempts']['hits'],b['attempts']['hits']),(12,12))
        self.assertTrue(all(x['replayed_steps']==1 and not x['sample_complete'] for x in (a,b)))
        r.pop('detail_limit')
        with self.assertRaisesRegex(ValueError,'EP_STACK_DETAIL_LENGTH'):
            joined()

    def test_start_step_is_a_real_step(self):
        visits=[[dict(step=step,frame={'dummy':True},frame_hash='h',extent=1,returned=1)
                 for step in (97,98)]]
        report=layers.encode_layers('e',4,['p'],visits)
        self.assertEqual(report['first_step'],97)
        report.update(steps=98,completed_steps=98,epoch='e')
        self.assertEqual(layers.decode_layers(report,4,['p']),visits)
        with self.assertRaisesRegex(ValueError,'EP_LAYER_COMPLETION'):
            layers.decode_layers(dict(report,first_step=96),4,['p'])
        with self.assertRaisesRegex(ValueError,'EP_LAYER_BATCH'):
            layers.encode_layers('e',4,['p'],[visits[0][::-1]])

    def test_display_keeps_lower_bound_distinct(self):
        from dcatpfi_tools.b3_display import service_query
        for keep in (0,96):
            r=dict(steps=300,retained_steps=keep,completed_steps=300,hits_lower_bound=True,
                   changed_operand_read=True,attempts=dict(hits=keep,consumed=299))
            msg=service_query('example',dict(ranks=[dict(rank=4,value=dict(owner='session',report=r))]))[-1]
            self.assertIn('消费 299',msg)
            self.assertIn('已消费改动槽',msg)
            self.assertIn('命中至少 96' if keep else '未采样命中步数',msg)
