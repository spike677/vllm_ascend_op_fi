import copy,unittest
from types import SimpleNamespace as N
from tools.effect_persistent_hits import PersistentScaleHitReader
from tools.effect_persistent_adapter import PersistentAdapter,PersistentSession
from tools.product_effect_probe import COUNTERS
from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress,IngressRefused


class PersistentEffects(unittest.TestCase):
    def test_lm_head_actual_owner_and_nonowner_reads_remain_distinct(self):
        from tools.effect_vocab_guard import LMHeadHitReader,MECHANISM
        for rank in (0,1):
            p=N(module=N(shard_indices=N(org_vocab_start_index=rank*100,org_vocab_end_index=(rank+1)*100)),
                local_rows=[] if rank else [10,11,12],label='model.lm_head.weight',requests=[])
            worker=N(_demoncat_worker_fault_runtime=N(_leases={MECHANISM:N(provider=p)}))
            reader=LMHeadHitReader(worker,MECHANISM);reader.begin()
            event=dict(request_id='r',consumer='aten::linear',guard=bool(rank))
            if not rank:event.update(consumed=True,target_token_ids=[10,11,12],weight_sha256='a'*64)
            p.requests.append(event);o=reader.read([dict(request_id='r',logical_request='q',position=0)])
            self.assertEqual(len(o['hits']),int(rank==0));self.assertEqual(len(o['ineligible_calls']),rank)
            p.requests.append(dict(event,request_id='foreign'))
            with self.assertRaisesRegex(ValueError,'REQUEST_CONSUMER_UNPROVEN'):
                reader.read([dict(request_id='r',logical_request='q',position=1)])

    def test_body_evidence_requires_whole_nz_and_auxiliary_restore(self):
        for bad in (None,'missing_aux','padding','bytes','format','scale'):
            s=object.__new__(PersistentSession);s.owner='owner';s.worker_identity=[{'rank':0}]
            s.client=N(identity=N(tenant_id='tenant'))
            event={k:int(k!='failed') for k in COUNTERS}
            event.update(restore_kind='BYTE_EXACT_SAME_ALLOCATION_GENERATION',changed_elements=8)
            proof=dict(bytes=256,format=29,includes_padding=True,before_sha256='a'*64,restored_sha256='a'*64)
            state=dict(derived_copy='SOURCE_AUDITED_SINGLE_NZ_BODY_AUXILIARIES_UNCHANGED',failure=None,
                physical_byte_proofs={k:dict(proof) for k in ('weight','weight_scale','weight_offset','weight_scale_fp32')},
                events=[event],readers=[dict(request_id='r',device_read_complete=True,consumer='npu::npu_quant_matmul',
                    consumed_changed_body=True,scale_reader_proven=True)],reader_observations=1,
                recovery=dict(bytes_restored=True,resources_zero=True),owner='owner',
                leases=0,owned_hooks=0,inflight=0,registered=False,replay_pending=False)
            if bad=='missing_aux':state['physical_byte_proofs'].pop('weight_scale_fp32')
            elif bad=='padding':state['physical_byte_proofs']['weight']['includes_padding']=False
            elif bad=='bytes':state['physical_byte_proofs']['weight_offset']['restored_sha256']='b'*64
            elif bad=='format':state['physical_byte_proofs']['weight']['format']=2
            elif bad=='scale':state['readers'][0]['scale_reader_proven']=False
            s.stopped=dict(recovery=dict(restored=True),canary=dict(before=['exact'],after=['exact']),cleanup=dict(
                unregister=[dict(worker={'rank':0},status='ACTION_COMPLETED',attachment=dict(tenant_id='tenant'),response=dict(provider_state=state))],
                detach=[dict(worker={'rank':0},status='DETACHED',ownership_retained=False)]))
            with self.subTest(bad=bad):
                if bad:
                    with self.assertRaises(ValueError):s.evidence()
                else:self.assertTrue(s.evidence()['ranks'][0]['bytes_restored'])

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

    def test_body_reader_requires_both_real_body_and_unchanged_scale_consumer(self):
        for mechanism in ('external.row2_faulty_requant','external.row2_param_perturb'):
            for fault in (None,'body','scale'):
                _,p,event,_=self.fixture()
                event.pop('consumed_changed_scale');event.update(consumed_changed_body=True,scale_reader_proven=True)
                worker=N(_demoncat_worker_fault_runtime=N(_leases={mechanism:N(provider=p)}))
                reader=PersistentScaleHitReader(worker,mechanism)
                if fault:event[dict(body='consumed_changed_body',scale='scale_reader_proven')[fault]]=False
                p.requests.append(event)
                with self.subTest(mechanism=mechanism,fault=fault):
                    if fault:
                        with self.assertRaisesRegex(ValueError,'REAL_CONSUMER_UNPROVEN'):
                            reader.read([dict(request_id='r',logical_request='q',position=0)])
                    else:self.assertEqual(len(reader.read([dict(request_id='r',logical_request='q',position=0)])['hits']),1)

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
