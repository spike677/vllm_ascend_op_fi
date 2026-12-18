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
            left,right=[StepPages(root,'0'*64,[12,4],i,4) for i in (12,4)]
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
