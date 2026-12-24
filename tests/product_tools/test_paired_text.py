"""Paired text review uses real binding reports and simulated Q/K frame producers."""
from copy import deepcopy
import hashlib
import json
import unittest
from unittest.mock import patch
import os
from tools.service_validation import paired_text as review, visual_cases
import test_text_replica as fixture


class Replay(unittest.TestCase):
    def setUp(self):
        self.case=fixture.Replica()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()
        self.name='b3.row6.position_clip'

    def reports(self,*,empty=False):
        c=self.case
        self.sites=c.grant(self.name)
        reports={}
        bindings=[]
        for i,rank in enumerate(c.rank):
            b,stamp=c.bind(self.name,i)
            side=i//len(c.owners.tp[0])
            c.runners[i].execute_model(fixture.batch('seq-'+str(side)),
                                       dummy_run=(empty and side==1))
            reports[rank]=b.snapshot()
            bindings.append((b,stamp))
        self.bs=bindings
        return reports

    def check(self,reports,previous=None):
        return review.summarize(self.case.owners,self.case.ids,self.name,reports,previous)

    def test_joint_exclusions_do_not_hide_later_reads(self):
        from test_text_execution import joint,prepare_joint,joint_proxy
        c=self.case
        self.enterContext(patch.object(fixture.Owner,fixture.text.JOINT,joint,create=True))
        self.enterContext(patch.object(fixture.text,'capability_state',return_value=(None,True)))
        fixture.bind_many(c)
        originals=[]
        for i,r in enumerate(c.runners):
            originals.append(list(r.calls))
            for k,owner in enumerate(r.calls):
                prepare_joint(owner,k==2)
            c.inv[i]=fixture.adapter.Inventory(r,c.ids[i])
        name='b3.row18.norm_output'
        sites={str(x['rank']):x for x in c.grant(name)}
        bindings=[c.bind(name,i) for i in range(len(c.rank))]
        previous=None
        waves=[]
        for wave,excluded in enumerate(([0,2],[1],[0,1,2],[])):
            reports={}
            for i,rank in enumerate(c.rank):
                r=c.runners[i]
                r.calls=[joint_proxy(o) if k in excluded else o for k,o in enumerate(originals[i])]
                r.execute_model(fixture.batch(f'seq-{wave}-{i//2}'))
                report=deepcopy(bindings[i][0].snapshot())
                self.assertIsNone(report['first_failure'])
                reports[rank]=report
            groups=review.summarize(c.owners,c.ids,name,reports,previous,sites=sites)
            for g in groups:
                self.assertEqual(g['changed_and_read'],len(excluded)!=3)
                for counts in g['reads_by_shard_and_site']:
                    self.assertEqual([k for k,n in enumerate(counts) if not n],list(excluded))
            waves.append(dict(groups=groups))
            previous=reports
        coverage=review.layer_coverage(c.owners,sites,waves)
        self.assertTrue(coverage['all_sites_read'])
        for member in coverage['layer_coverage']:
            self.assertEqual(list(member['joint_excluded'].values()),[2,2,2])
        bad=deepcopy(sites)
        bad[str(c.rank[0])]['dispatch']['hot']=False
        with self.assertRaisesRegex(ValueError,'TEXT_JOINT_SCOPE'):
            review.summarize(c.owners,c.ids,name,reports,sites=bad)
        for b,stop in bindings:
            self.assertTrue(b.step('applied',stop,name)['bytes_verified'])

    def test_legitimate_replication_and_checkpoint(self):
        c=self.case
        first=self.reports()
        self.assertEqual([g['unique'] for g in self.check(first)],[1,1])
        second={}
        for i,rank in enumerate(c.rank):
            b,stamp=self.bs[i]
            c.runners[i].execute_model(fixture.batch('other-'+str(i//2)))
            second[rank]=b.snapshot()
            self.assertTrue(b.step('applied',stamp,self.name)['bytes_verified'])
        result=self.check(second,first)
        self.assertEqual([g['scheduled'] for g in result],[[3],[3]])
        self.assertEqual([g['boundary_reads'] for g in result],[1,1])
        self.assertEqual([g['changed_by_shard'] for g in result],[[2,2],[2,2]])
        with self.assertRaisesRegex(ValueError,'STEP_HISTORY'):
            self.check(first,second)

    def test_no_cross_engine_deduplication(self):
        rows=self.reports()
        tp=self.case.owners.tp
        for rank in tp[1]:
            rows[rank]['replica_axis']['steps'][0]['requests']=rows[tp[0][0]]['replica_axis']['steps'][0]['requests']
        with self.assertRaisesRegex(ValueError,'CROSS_ENGINE'):
            self.check(rows)

    def test_wrong_donor_missing_worker_and_slot(self):
        reports=self.reports()
        rank=self.case.rank[-1]
        for field,bad,reason in (('mapped',[[[4095,4095],[4096,4095],[4097,4096]]],'DONOR'),
                                 ('slots',[32],'REQUEST_AXIS'),('slots',[3],'TP_REPLICA'),
                                 ('counts',[2],'DONOR'),('changed_rows',4,'PADDING')):
            rows=deepcopy(reports)
            rows[rank]['replica_axis']['steps'][0][field]=bad
            if field=='slots' and reason=='TP_REPLICA':
                # Keep the local boundary record valid to exercise the TP
                # disagreement even for newer workers that retain first_clip.
                for point in rows[rank]['points']:
                    if 'first_clip' in point:
                        point['first_clip']['slot']=bad[0]
            with self.assertRaisesRegex(ValueError,reason):
                self.check(rows)
        with self.assertRaisesRegex(ValueError,'MEMBER_ORDER'):
            self.check(dict(reversed(list(reports.items()))))
        reports.pop(rank)
        with self.assertRaisesRegex(ValueError,'MEMBER_ORDER'):
            self.check(reports)

    def test_clip_changed_only_on_eligible_rows(self):
        c=self.case
        reports=self.reports()
        sites={str(x['rank']):x for x in self.sites}
        def verify(rows):
            return review.summarize(c.owners,c.ids,self.name,rows,sites=sites)
        for g in verify(reports):
            self.assertEqual((g['clip_eligible'],g['changed_by_shard']),(2,[2,2]))
        # Keep both shards and all site totals consistent. Position 4095
        # cannot have changed although the step scheduled three rows.
        wrong=deepcopy(reports)
        for rank in c.owners.tp[0]:
            wrong[rank]['replica_axis']['steps'][0]['changed_rows']=3
            wrong[rank]['points'][0]['changed_rows']=3
        with self.assertRaisesRegex(ValueError,'TEXT_CHANGED_DOMAIN'):
            verify(wrong)
        for x in c.ids:
            x['runtime']['max_model_len']=4097
        with self.assertRaisesRegex(ValueError,'TEXT_POSITION_RANGE'):
            verify(reports)

    def test_previous_position_per_request_and_all_tables(self):
        c=self.case
        fixture.bind_many(c)
        self.name='b3.row22.position_row_swap'
        reports=self.reports()
        sites={str(x['rank']):x for x in self.sites}
        def verify(rows):
            return review.summarize(c.owners,c.ids,self.name,rows,sites=sites)
        for rank in c.owners.tp[0]:
            r=reports[rank]
            s=r['replica_axis']['steps'][0]
            # Three scheduled rows in two spans, followed by one padding row.
            s.update(counts=[1,2],slots=[31,0],requests=s['requests']+['a'*64],
                     mapped=[[[0,0]],[[4096,4095],[4097,4096]]])
            r['readers']*=2
        with self.assertRaisesRegex(ValueError,'TEXT_CHANGED_DOMAIN'):
            verify(reports)
        for rank in c.owners.tp[0]:
            r=reports[rank]
            s=r['replica_axis']['steps'][0]
            for edge,p in zip(s['edges'],r['points'],strict=True):
                edge[1:]=[128,2]
                p['changed_rows']=2
            s.update(changed=128*len(s['edges']),changed_rows=2*len(s['edges']))
        a,b=verify(reports)
        self.assertEqual((a['unique'],b['unique']),(2,1))
        # Only the final physical reader lacks row 4097.
        for site in sites.values():
            site['replica']['by_site'][-1]['shape'][0]=4097
        with self.assertRaisesRegex(ValueError,'TEXT_POSITION_RANGE'):
            verify(reports)

    def test_schedule_budget_across_requests_excludes_padding(self):
        c=self.case
        self.name='b3.row30.norm_variance_under'
        reports=self.reports()
        for limit in (4096,8192):
            for x in c.ids:
                x['runtime']['max_batched_tokens']=limit
            for valid in (limit-1,limit,limit+1):
                rows=deepcopy(reports)
                for rank in c.owners.tp[0]:
                    r=rows[rank]
                    s=r['replica_axis']['steps'][0]
                    s.update(counts=[valid-2,2],slots=[31,0],requests=s['requests']+['a'*64],
                             physical=valid+valid%2)
                    r.update(readers=2,padding=valid%2)
                if valid>limit:
                    with self.assertRaisesRegex(ValueError,'SAMPLE_STEP_BUDGET'):
                        self.check(rows)
                else:
                    a,b=self.check(rows)
                    self.assertEqual((a['scheduled'],b['scheduled']),([2,valid-2],[3]))
        c.ids[-1]['runtime']['max_batched_tokens']=4096
        with self.assertRaisesRegex(ValueError,'SAMPLE_BUDGET_DRIFT'):
            self.check(reports)

    def test_idle_side_and_real_readers(self):
        self.name='b3.row18.norm_output'
        a,b=self.check(self.reports(empty=True))
        self.assertEqual((a['changed_and_read'],b['dummy'],b['changed_and_read']),(True,1,False))

    def test_installed_grant_and_per_member_drift(self):
        c=self.case
        self.reports()
        scope=json.loads(c.temp.read_bytes())
        grant=dict(scope,sha256=hashlib.sha256(json.dumps(scope,sort_keys=True).encode()).hexdigest())
        view=dict(identity=c.ids,sites=[dict(ok=True,rank=r['rank'],boot=r['boot'],
                   sites={self.name:r}) for r in self.sites])
        self.assertEqual(len(review.bindings([view],c.owners,self.name,grant)),4)
        raw=json.dumps(scope,indent=1).encode()+b'\n'
        original=dict(scope,sha256=hashlib.sha256(raw).hexdigest())
        self.assertEqual(len(review.bindings([view],c.owners,self.name,original,wire=raw)),4)
        with self.assertRaisesRegex(ValueError,'TEXT_GRANT'):
            review.bindings([view],c.owners,self.name,original,wire=raw.rstrip())
        with self.assertRaisesRegex(ValueError,'TEXT_GRANT'):
            review.bindings([view],c.owners,self.name,dict(original,expires=False),wire=raw)
        grant['targets'][self.name][str(c.rank[2])]='9'*64
        with self.assertRaisesRegex(ValueError,'GRANT'):
            review.bindings([view],c.owners,self.name,grant)

    def test_service_capacity_and_inputs(self):
        with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-2x1'):
            self.case.group(1)
            self.assertEqual([g['unique'] for g in self.check(self.reports())],[1,1])
        for name in fixture.adapter.NAMES:
            groups=visual_cases.text_waves(name)
            self.assertEqual(len(groups),3)
            hashes=sum(visual_cases.text_hashes(name),[])
            self.assertEqual(len(set(hashes)),len(hashes))
            for wave in groups:
                prompts=[visual_cases.text_request(i)['messages'][0]['content'] for i in wave]
                self.assertTrue(all(type(p) is str for p in prompts))
                self.assertEqual(sum(p.count(' blue')==4098 for p in prompts),int(name==self.name))

class Drain(unittest.TestCase):
    def test_draining_may_only_advance_native_dummy_counter(self):
        key=['service','owner',3,'v']
        def sample(n):
            return dict(readers=2,replica_axis=dict(steps=[{'changed_rows':2}],no_forward=1,dummy=n))
        q={7:sample(12)}
        sites={'7':dict(replica={'shape':[9]})}
        ev=dict(prepared_workers=[dict(rank=7,binding=list(key),report=sample(24))],
                applied=[dict(rank=7,final=sample(25),operands={'shape':[9]})])
        self.assertEqual(review.shutdown_reports(q,ev,sites,key),{'7':[12,24,25]})
        self.assertEqual(q[7],sample(12))
        for stage in ('prepared_workers','applied'):
            for field,val in [('dummy',11),('dummy',True),('no_forward',2),('steps',[])]:
                broken=deepcopy(ev)
                broken[stage][0]['report' if stage=='prepared_workers' else 'final']['replica_axis'][field]=val
                with self.assertRaises(ValueError):
                    review.shutdown_reports(q,broken,sites,key)
        for stage,field,val in [('prepared_workers','binding',None),('applied','operands',{}),
                                ('applied','rank',8),('prepared_workers','rank',8)]:
            broken=deepcopy(ev)
            broken[stage][0][field]=val
            with self.assertRaises(ValueError):
                review.shutdown_reports(q,broken,sites,key)
        with self.assertRaises(ValueError):
            review.shutdown_reports({**q,10:sample(12)},ev,sites,key)

    def test_local_decoder_empty_steps_are_not_sampler_or_reader_evidence(self):
        from fault_injection.b3 import service_local_roles as m
        for name,adapter in [(m.GATE_NAME,m.ReplicaGate),(m.MLP_NAME,m.ReplicaMLP)]:
            spec=m.CONTRACTS[name]
            site=dict(replica={'layout':[1]},role=spec.role.key,binding_method=adapter.__name__,
                      semantic=dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode),
                      dispatch=dict(paths=['layer'],consumer=spec.role.reader('q4')))
            key=['run','owner',3,name]
            def sample(n):
                return dict(readers=60,changed=60,replica_axis=dict(dummy=0,no_forward=n,steps=[{'id':1}]))
            ev=dict(prepared_workers=[dict(rank=3,binding=key,report=sample(1))],
                    applied=[dict(rank=3,final=sample(1),operands=site['replica'])])
            def check():
                return review.shutdown_reports({3:sample(0)},ev,{'3':site},key,traffic=(12,18,6))
            self.assertEqual(check()[1],{'3':[0,1,1]})
            self.assertFalse(review._scheduled_layers(m.SAMPLING_NAME,{'3':site}))
            for part,field in [(site,'binding_method'),(site,'role'),(site['dispatch'],'consumer'),
                               (site['semantic'],'version'),(site['semantic'],'gain')]:
                with patch.dict(part,{field:'unknown'}),self.assertRaisesRegex(ValueError,'TEXT_EMPTY_ADAPTER'):
                    check()
            with patch.dict(ev['applied'][0]['final'],readers=61),self.assertRaisesRegex(ValueError,'TEXT_RESTORE'):
                check()

    def test_attention_runtime_rejects_a_request_in_an_empty_step(self):
        from inspect import signature
        from types import SimpleNamespace
        from fault_injection.b3 import service_attention_replica as m
        def original(output,dummy_run=False,is_profile=False):
            return output
        for adapter in (m.DestinationLayers,m.ReplayLayers):
            session=adapter.__new__(adapter)
            session.inventory=SimpleNamespace(signature=signature(original))
            session.frame=session.pending=session.thread=None
            session.points=[]
            session.empty=session.dummy=0
            output=SimpleNamespace(total_num_scheduled_tokens=0,num_scheduled_tokens={})
            self.assertIs(session.execute(original,output),output)
            self.assertIs(session.execute(original,output,dummy_run=True),output)
            output.num_scheduled_tokens={'late':1}
            with self.assertRaisesRegex(ValueError,'LOCAL_EMPTY'):
                session.execute(original,output)
            self.assertEqual((session.empty,session.dummy),(1,1))

    def test_attention_drain_requires_zero_business_delta_and_exact_scope(self):
        from fault_injection.b3 import service_attention_replica as m
        for name,adapter,point in [(m.DESTINATION_NAME,m.DestinationLayers,m.Q4Destination),
                                   (m.MASS_NAME,m.ReplayLayers,m.Q4Replay)]:
            spec=m.CONTRACTS[name]
            key=['run','owner',4,name]
            site=dict(role=spec.role.key,binding_method=adapter.__name__,method=point.__name__,
                      replica={'layout':[3]},dispatch=dict(model='q4',paths=['x'],consumer=spec.role.reader('q4')),
                      semantic=dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode))
            def report(dummy,empty):
                return dict(readers=15,persistent_writes=0,points=[{'reads':15}],first_failure=None,
                            replica_axis=dict(dummy=dummy,no_forward=empty,steps=[{'rows':1}]))
            last={3:report(11,3),5:report(8,6)}
            ev=dict(prepared_workers=[],applied=[])
            sites={'3':site,'5':deepcopy(site)}
            for rank,empty in ((3,4),(5,6)):
                ev['prepared_workers'].append(dict(rank=rank,binding=key,report=report(24,empty)))
                ev['applied'].append(dict(rank=rank,operands=site['replica'],final=report(25,empty)))
            def check(traffic=(17,23,6)):
                return review.shutdown_reports(last,ev,sites,key,traffic=traffic)
            self.assertEqual(check()[1],{'3':[3,4,4],'5':[6,6,6]})
            with self.assertRaisesRegex(ValueError,'TEXT_RESTORE'):
                check(None)
            with self.assertRaisesRegex(ValueError,'TEXT_EMPTY_INGRESS'):
                check((17,24,6))
            for where,field in [(site,'method'),(site,'binding_method'),(site,'role'),(site['dispatch'],'model'),
                                (site['dispatch'],'consumer'),(site['semantic'],'version'),(site['semantic'],'mode')]:
                with patch.dict(where,{field:'other'}),self.assertRaisesRegex(ValueError,'TEXT_EMPTY_ADAPTER'):
                    check()
            end=ev['applied'][0]['final']
            for field,bad in [('readers',16),('points',[]),('persistent_writes',1),('first_failure','late')]:
                with patch.dict(end,{field:bad}),self.assertRaisesRegex(ValueError,'TEXT_RESTORE'):
                    check()
            for value in (5,True,2):
                with patch.dict(end['replica_axis'],no_forward=value),self.assertRaisesRegex(ValueError,'TEXT_EMPTY_COUNTER'):
                    check()

    def test_layered_cache_zero_work_requires_same_reader_generation_and_traffic(self):
        from fault_injection.b3 import service_cache_replica as cache
        for name in cache.NAMES:
            spec=cache.CONTRACTS[name]
            key=['run','owner',3,name]
            site=dict(replica={'layout':[1]},role=spec.role.key,method=cache.adapter_for(spec.role).__name__,
                      dispatch=dict(name=name,mode=spec.mode,version=spec.version,reader=spec.role.reader('q4')))
            def report(n,d):
                return dict(steps=9,readers=10,changed=2,first_failure=None,restored=2,
                            replica_axis=dict(dummy=d,no_forward=n,steps=[dict(requests=['r'])]))
            old={7:report(5,6)}
            ev=dict(prepared_workers=[dict(rank=7,binding=key,report=report(6,8))],
                    applied=[dict(rank=7,final=report(6,9),operands=site['replica'])])
            def check(data=ev,traffic=(12,18,6)):
                return review.shutdown_reports(old,data,{'7':site},key,traffic=traffic)
            self.assertEqual(check(),({'7':[6,8,9]},{'7':[5,6,6]}))
            with self.assertRaisesRegex(ValueError,'TEXT_RESTORE'):
                check(traffic=None)
            with self.assertRaisesRegex(ValueError,'TEXT_EMPTY_INGRESS'):
                check(traffic=(12,19,6))
            for part,field in [(site,'method'),(site,'role'),(site['dispatch'],'reader'),
                               (site['dispatch'],'version'),(site['dispatch'],'mode')]:
                with patch.dict(part,{field:'unknown'}),self.assertRaisesRegex(ValueError,'TEXT_EMPTY_ADAPTER'):
                    check()
            for part in ['readers','changed','steps','restored','first_failure']:
                bad=deepcopy(ev)
                bad['applied'][0]['final'][part]=42
                with self.assertRaisesRegex(ValueError,'TEXT_RESTORE'):
                    check(bad)
            bad=deepcopy(ev)
            bad['applied'][0]['final']['replica_axis']['no_forward']+=1
            with self.assertRaisesRegex(ValueError,'TEXT_EMPTY_COUNTER'):
                check(bad)

    def test_idle_before_pause_requires_audited_text_traffic(self):
        from fault_injection.b3.service_text_replica import METHOD
        name='b3.row18.norm_output'
        key=['service','owner',3,name]
        def report(empty,dummy):
            return dict(steps=1,readers=2,pins=6,persistent_writes=0,first_failure=None,
                        replica_axis=dict(steps=[{'changed_rows':2}],no_forward=empty,dummy=dummy))
        q={7:report(3,9)}
        sites={'7':dict(replica={'shape':[9]},method=METHOD,dispatch=dict(name=name))}
        ev=dict(prepared_workers=[dict(rank=7,binding=key,report=report(4,24))],
                applied=[dict(rank=7,final=report(4,25),operands={'shape':[9]})])
        def audit(data=ev,traffic=(7,13,6)):
            return review.shutdown_reports(q,data,sites,key,traffic=traffic)
        self.assertEqual(audit(),({'7':[9,24,25]},{'7':[3,4,4]}))
        with self.assertRaisesRegex(ValueError,'TEXT_RESTORE'):
            review.shutdown_reports(q,ev,sites,key)
        for traffic in ((7,14,6),(7,13,5),(False,6,6),(7,7,0)):
            with self.assertRaisesRegex(ValueError,'TEXT_EMPTY_INGRESS'):
                audit(traffic=traffic)
        with patch.dict(sites['7'],method='other'), self.assertRaisesRegex(ValueError,'TEXT_EMPTY_ADAPTER'):
            audit()
        for n in (True,-1,2,5):
            broken=deepcopy(ev)
            broken['applied'][0]['final']['replica_axis']['no_forward']=n
            with self.assertRaisesRegex(ValueError,'TEXT_EMPTY_COUNTER'):
                audit(broken)
        for field,val in [('readers',3),('pins',5),('steps',2),('first_failure','STALE'),('persistent_writes',1)]:
            for stage,slot in (('prepared_workers','report'),('applied','final')):
                broken=deepcopy(ev)
                broken[stage][0][slot][field]=val
                with self.assertRaisesRegex(ValueError,'TEXT_RESTORE'):
                    audit(broken)
        self.assertEqual(q[7],report(3,9))
