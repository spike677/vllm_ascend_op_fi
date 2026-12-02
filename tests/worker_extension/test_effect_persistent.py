import copy,unittest
from types import SimpleNamespace as N
from tools.effect_persistent_hits import PersistentScaleHitReader
from tools.effect_persistent_adapter import PersistentAdapter
from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress,IngressRefused


class PersistentEffects(unittest.TestCase):
    def fixture(self):
        writes=[dict(applied=1,consumed=1,failed=0)]
        p=N(label='model.layers.0.proj.weight_scale',requests=[],regions=N(snapshot=lambda:dict(events=writes)))
        worker=N(_demoncat_worker_fault_runtime=N(_leases={'external.row21_param_perturb':N(provider=p)}))
        reader=PersistentScaleHitReader(worker,'external.row21_param_perturb')
        event=dict(request_id='r',consumer='npu::npu_quant_matmul',device_read_complete=True,
            consumed_changed_scale=True,input_before_sha256='a'*64,input_after_sha256='b'*64)
        return reader,p,event,writes

    def test_one_persistent_write_many_actual_readers_not_many_writes(self):
        reader,p,event,writes=self.fixture()
        for pos in range(4):
            p.requests.append(copy.deepcopy(event))
            out=reader.read([dict(request_id='r',logical_request='question',position=pos)])
            self.assertEqual(len(out['hits']),1)
            self.assertEqual(out['hits'][0]['persistent_write_count'],1)
            self.assertEqual(out['hits'][0]['requests'][0]['generation_position'],pos)
        self.assertEqual(reader.read([dict(request_id='r',logical_request='question',position=3)])['hits'],[])
        self.assertEqual(len(writes),1)

    def test_missing_foreign_or_incomplete_consumer_cannot_be_counted(self):
        for kind in ('foreign','completion','write','consumer'):
            reader,p,event,writes=self.fixture()
            if kind=='foreign':event['request_id']='other'
            elif kind=='completion':event['device_read_complete']=False
            elif kind=='write':writes[0]['consumed']=0
            else:event['consumer']='inferred_qmm'
            p.requests.append(event)
            with self.subTest(kind=kind),self.assertRaisesRegex(ValueError,'UNPROVEN'):
                reader.read([dict(request_id='r',logical_request='question',position=0)])

    def test_off_probe_keeps_public_ingress_closed_and_drains_real_submission(self):
        g=PersistentIngress(validate_request=lambda r:None if r=={'tokens':4} else 'RANGE',
            drain_backend=lambda **kw:dict(inflight=0,pending_submissions=0,aborts_completed=True))
        owner='same-owner';calls=[]
        def pause():calls.append('drain');return g.pause_and_drain(owner,timeout=10)
        client=N(ingress=g,identity=N(owner=owner),canary_request={'tokens':4},_pause=pause)
        def sender(prompts,sampling):
            self.assertFalse(g.snapshot()['accepting']);self.assertEqual(g.snapshot()['inflight'],1)
            with self.assertRaises(IngressRefused):
                with g.request({'tokens':4}):self.fail('Public ingress reopened during OFF')
            calls.append('real-http');return {'reply':'complete'}
        a=PersistentAdapter(None,sender,{})
        a.active_session=N(client=client);pause()
        self.assertEqual(a.infer(['q'],{'max_tokens':4}),{'reply':'complete'})
        self.assertEqual(calls,['drain','drain','real-http','drain'])
        self.assertTrue(g.snapshot()['backend_drained']);self.assertFalse(g.snapshot()['accepting'])
        g.release(owner)
