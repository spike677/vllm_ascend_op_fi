"""Refuse incomplete or stale read evidence from a shared QSA producer."""
import copy
import json
import unittest

from tools.service_validation.qsa_producer_review import production


class ConsumerEvidence(unittest.TestCase):
    def setUp(self):
        self.paths={'main','index'}
        self.record=dict(physical_reads=dict(main=2,index=2),valid_rows=dict(main=5,index=5),
            physical_rows=dict(main=6,index=5),changed_rows=dict(main=2,index=2),
            multi_reads=dict(main=1,index=1),multi_changed_rows=dict(main=2,index=2),
            unobserved=[],open_step=False,first_failure=None,
            producer_members={'1':1,'2':1},routes=dict(shared=2),route_sizes={'shared/2-254':2},
            events=dict(steps=2,producers=2,declared_reads=4,readers=4,closed_producers=2,
                        valid_rows_read=10,changed_reads=2,NOT_CO_SCHEDULED=1),
            readers=4,attempts=dict(attempts=4,hits=2,consumed=4,skips=2,failed=0))

    def test_two_readers_once_per_packet(self):
        summary=production(self.record,self.paths,True)
        self.assertEqual(summary['producers'],2)
        self.assertEqual(summary['reads'],4)
        self.assertEqual(summary['skipped_single'],1)
        self.assertEqual(summary['valid_rows'],10)
        self.assertEqual(summary['physical_rows'],11)
        self.assertEqual(summary['multi_changed_rows'],4)

    def test_reject_missing_or_misattributed_observations(self):
        for field,key,value in [('multi_changed_rows','index',1),('physical_rows','main',4),
            ('producer_members','1',0),('events','NOT_CO_SCHEDULED',0),('events','closed_producers',1),
            ('events','valid_rows_read',11),('routes','shared',1),('multi_reads','main',0),
            ('attempts','hits',3),('physical_reads','unrelated',1),('changed_rows','main',True)]:
            bad=copy.deepcopy(self.record)
            bad[field][key]=value
            with self.subTest(field=field,key=key),self.assertRaises(ValueError):
                production(bad,self.paths,True)
        with self.assertRaises(ValueError):
            production(self.record,{'main'},True)
        with self.assertRaises(ValueError):
            production(self.record,self.paths,False)

    def test_read_edge_requires_restore_of_all_modified_rows(self):
        from tools.service_validation.qsa_producer_review import validate_operand
        r=copy.deepcopy(self.record)
        r['recovery_required']=False
        r['events'].update(intact_pairs=4,borrowed_rows=4,restored_rows=4,eligible_pairs=4)
        validate_operand(r,'previous')
        r['events']['restored_rows']=3
        with self.assertRaisesRegex(ValueError,'RESTORE_COUNT'):
            validate_operand(r,'previous')
        r['events'].update(borrowed_rows=0,restored_rows=0,scaled_rows=10)
        with self.assertRaisesRegex(ValueError,'TRANSFER_COUNT'):
            validate_operand(r,'transfer')
        r['changed_rows']=dict(main=5,index=5)
        validate_operand(r,'transfer')
        r['recovery_required']=True
        with self.assertRaisesRegex(ValueError,'UNCERTAIN_INPUT'):
            validate_operand(r,'transfer')

    def test_real_length_is_joined_to_each_physical_consumer(self):
        from test_qsa_prebound import Prebound
        from fault_injection.b3 import service_qsa_prebound as q
        from tools.service_validation.qsa_producer_review import classify_reads
        case=Prebound()
        case.setUp()
        self.addCleanup(case.doCleanups)
        names=q.NAMES+q.READERS
        rig,inv=case.build(0,names)
        self.assertEqual(len(names),7)
        for name in names:
            session=q.Session(rig.runner,inv.targets[name],rig.ops,q.RECIPES[name],measure=False)
            session.attach()
            try:
                prior={}
                for n in (255,256,257,258):
                    rig.shared=n<=256
                    rig.run(n-1)  # Fixture appends one physical padding row.
                    row=json.loads(json.dumps(session.report()))
                    paths=set(session.dispatch.modules)
                    summary=classify_reads(row,paths,q.RECIPES[name].mode=='shared_int8',prior)
                    prior=row['reader_routes']
                self.assertEqual(summary['shared/255']['paths'],20)
                self.assertEqual(summary['shared/256']['paths'],20)
                self.assertEqual(summary['local/257']['paths'],20)
                self.assertEqual(summary['local/258+']['paths'],10)
                self.assertEqual(summary['shared/256']['physical_rows'],10*(256+255))
                prior[next(iter(paths))]['shared/255']['calls']+=1
                with self.assertRaisesRegex(ValueError,'ROUTE_'):
                    classify_reads(row,paths,False,{})
            finally:
                session.detach()

    def test_replay_real_adapter(self):
        from test_qsa_prebound import Prebound
        from fault_injection.b3 import service_qsa_prebound as q
        rig_case=Prebound()
        rig_case.setUp()
        self.addCleanup(rig_case.doCleanups)
        for n in q.NAMES:
            rig,inv=rig_case.build(0)
            target=inv.targets[n]
            session=q.Session(rig.runner,target,rig.ops,q.RECIPES[n],measure=False)
            session.attach()
            try:
                rig.run(7)
                rig.shared=False
                rig.run(9)
                x=production(json.loads(json.dumps(session.report())),set(session.dispatch.modules),
                    q.RECIPES[n].mode=='shared_int8')
                self.assertEqual(x['routes'],dict(shared=10,local=20))
                self.assertEqual(x['reads'],40)
            finally:
                session.detach()

class GroupedAudit(unittest.TestCase):
    def test_observed_shards_and_counter_regressions(self):
        from tools.service_validation.qsa_producer_review import grouped_report
        plan=dict(paths=['layer'],k=2,fused=[True])
        edges={'layer.w2':1,'layer.w13':1}
        row=dict(steps=1,completed_steps=1,open_step=False,first_failure=None,
                 unobserved=[],rejected=0,recovery_required=False,readers=2,
                 attempts=dict(attempts=2,consumed=2,hits=2,skips=0,failed=0),
                 members={'2':2},physical_reads=edges,changed_rows={k:4 for k in edges},
                 multi_changed_rows={k:4 for k in edges},
                 events=dict(intact_pairs=2,combined=1,w2=1,fused=1,hits=2,changed=8,
                             valid=8,skipped_slots=4))
        prior={}
        out=grouped_report(row,plan,prior)
        self.assertEqual((out['reads'],out['without_multi'],out['valid_rows']),(2,[],8))
        bound=dict(plan,adapter='w4a8_grouped.3',mode='transfer',intermediate=16)
        current=copy.deepcopy(row)
        current['events'].update(private_codes=1,private_code_bytes=6*8,private_post_changed=1)
        self.assertEqual(grouped_report(current,bound,{})['private_codes'],1)
        swap=dict(bound,mode='previous')
        borrowed=copy.deepcopy(row)
        borrowed['events'].update(borrowed_w2=1,restored_w2_rows=4,restored_w2_bytes=48)
        self.assertEqual(grouped_report(borrowed,swap,{})['restored_w2_rows'],4)
        with self.assertRaisesRegex(ValueError,'UNEXPECTED_BORROW'):
            grouped_report(borrowed,bound,{})
        borrowed['events']['restored_w2_rows']=3
        with self.assertRaisesRegex(ValueError,'TERMINAL_BORROW'):
            grouped_report(borrowed,swap,{})
        for k,v in [('private_codes',0),('private_code_bytes',32),('private_post_changed',2)]:
            altered=copy.deepcopy(current)
            altered['events'][k]=v
            with self.assertRaisesRegex(ValueError,'PRIVATE_COVERAGE'):
                grouped_report(altered,bound,{})
        for key,field,value in [('events','combined',2),('events','skipped_slots',-1),
                                ('events','fused',0),('attempts','failed',1),
                                ('changed_rows','layer.w2',5),('physical_reads','layer.w13',True),
                                ('multi_changed_rows','other',1),('members','2',1)]:
            bad=copy.deepcopy(row)
            bad[key][field]=value
            with self.subTest(key=key,field=field),self.assertRaises(ValueError):
                grouped_report(bad,plan,{})
        with self.assertRaises(ValueError):
            grouped_report(row,plan,prior)
        bad=copy.deepcopy(row)
        bad['events']['skipped_slots']=0
        with self.assertRaises(ValueError):
            grouped_report(bad,plan,{'events':row['events']})

    def test_fused_output_only_cannot_claim_producer_coverage(self):
        from tools.service_validation.qsa_producer_review import activation_report
        plan=dict(paths=['l0'],experts=4,opaque_activation_layers=[0],
                  mode='shared_int8',unit='producer')
        counts={'l0.w13':3,'l0.w2':0}
        ids={'l0.w13':[1,3],'l0.w2':[1,3]}
        row=dict(physical_reads={p:2 for p in counts},expert_ids=ids,changed_rows=counts,
                 multi_changed_rows=counts,members={'1':2,'2':2},
                 changed_codes=counts,changed_scales=counts,events={'eligible':0,'restored':0},
                 omitted={'FUSED_SOURCE_UNEXPOSED':2,'NOT_CO_SCHEDULED':1})
        stats=dict(steps=2,changed_rows=3,without_multi=['l0.w2'])
        activation_report(row,plan,stats,{})
        self.assertEqual(stats['opaque'],['l0.w2'])
        self.assertEqual(stats['unchanged_visible'],[])
        self.assertEqual(stats['observed_expert_slots'],2)
        self.assertEqual(stats['expected_expert_slots'],4)
        for bad in (dict(row,expert_ids={'l0.w2':[1],'l0.w13':[3]}),
                    dict(row,changed_rows={'l0.w2':1,'l0.w13':3}),
                    dict(row,omitted={'NOT_CO_SCHEDULED':1}),
                    dict(row,multi_changed_rows={'l0.w13':2,'l0.w2':0})):
            with self.assertRaises(ValueError):
                activation_report(bad,plan,stats,{})

class ReadOnlyReference(unittest.TestCase):
    def setUp(self):
        self.group=dict(intermediate=8,paths=['a','b'],k=2)
        def evidence(n):
            return dict(bytes=n,before='0'*64,after='0'*64,changed=0,
                        low_nibble_preserved=n,add128=0)
        self.proof=dict(rank=0,boot='run1',pins=0,injections=0,qualification_granted=False,
                        scheduled=2,counters=dict(w2=2),
                        reads=[dict(site=k,layer=i,input_shape=[4,4],scale_shape=[4],
                                    stream_same=True,original_codes_held=True,original_scale_held=True,
                                    device_codes=True,device_scale=True,
                                    codes=evidence(16),scale=evidence(16))
                               for i,k in enumerate(self.group['paths'])])

    def check(self,p):
        from tools.service_validation.qsa_producer_review import reference_rank
        return reference_rank(p,'run1',0,self.group)

    def test_host_and_device_difference_are_independent(self):
        self.assertEqual(self.check(self.proof)['differences'],[])
        first,second=self.proof['reads']
        first['codes'].update(changed=16,add128=16,after='1'*64)
        second['device_scale']=False
        audit=self.check(self.proof)
        self.assertEqual(audit['add128'],16)
        self.assertEqual(audit['scale_changed'],0)
        self.assertEqual(audit['differences'][0]['failed_checks'],[])
        self.assertEqual(audit['differences'][1]['failed_checks'],['device_scale'])

    def test_reference_cannot_mix_workers_or_hide_changed_bytes(self):
        for bad in (dict(rank=1),dict(boot='run2'),dict(pins=1),dict(injections=1),
                    dict(reads=self.proof['reads'][:1]),dict(scheduled=1)):
            with self.assertRaises(ValueError):
                self.check(dict(self.proof,**bad))
        for bad in (dict(bytes=17),dict(changed=1),dict(add128=1),dict(after='1'*64),
                    dict(low_nibble_preserved=15),dict(before='x'*64)):
            copy1=copy.deepcopy(self.proof)
            copy1['reads'][0]['scale'].update(bad)
            with self.assertRaises(ValueError):
                self.check(copy1)

class SharedExpertPhysicalReads(unittest.TestCase):
    def test_nested_replay_cannot_turn_one_physical_pair_into_two(self):
        from tools.service_validation.qsa_producer_review import shared_edges
        dispatch=dict(geometry={'layers':[0,1]},replay=dict(start=1,window=2),
                      readers=[dict(gate='g0',down='d0'),dict(gate='g1',down='d1')])
        work=dict(forwards=1,rows=3,compacted=1,excluded=1)
        records={}
        for i,kind in enumerate(['direct','replay_cursor']):
            records[f'{i}/0/{kind}']=dict(logical=i,physical=0,mapping=kind,member=0,members=[0,1],
                mode='TENSOR_PARALLEL',consumed=True,path='A8_INT_FUSED',join='torch._foreach_add[0][0]',
                gate_scale='bf16_qmm',dequant_scale='fp32_swiglu',down_scale='bf16_qmm',
                start=0,rows=3-i,valid=3-i,executed=3-i,injections=0)
        report=dict(shared_rows={k:v['rows'] for k,v in records.items()},
                    shared_calls={k:1 for k in records},first_shared=records,first_failure=None,
                    physical_reads=dict(g0=2,d0=2),valid_rows=dict(g0=5,d0=5),physical_rows=dict(g0=5,d0=5),
                    events=dict(steps=1,joins=2,gate_activations=2,persistent_reads=4,
                                persistent_rows=10,valid_rows_read=10,failed=0),
                    readers=4,steps=1,changed_rows={},open_step=False,recovery_required=False,
                    unobserved=['d1','g1'],axis=dict(counts=dict(full_reads=1,full_rows=3,
                        compacted_reads=1,compacted_rows=2,excluded_rows=1,compacted_steps=1)))
        self.assertEqual(shared_edges(report,dispatch,work,0,{})['missing'],['d1','g1'])
        for change in (dict(unobserved=[]),dict(physical_reads=dict(g0=1,d0=1,g1=1,d1=1)),
                       dict(physical_rows=dict(g0=6,d0=6))):
            with self.assertRaises(ValueError):
                shared_edges(dict(report,**change),dispatch,work,0,{})
        records['1/0/replay_cursor']['join']='returned'
        with self.assertRaises(ValueError):
            shared_edges(report,dispatch,work,0,{})
