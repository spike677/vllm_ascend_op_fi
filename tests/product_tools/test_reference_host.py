import gc,hashlib,json,tempfile,tracemalloc,unittest
from pathlib import Path
from unittest.mock import patch,Mock
from dcatpfi_tools.reference_host.evidence import EvidenceStore,encoded,page,rotate,export_archive,sha_file
from dcatpfi_tools.reference_host.control import ControlState,EvidenceRequests,COUNTERS,LIMIT
from dcatpfi_tools.reference_host.clients import ReferenceProductClient,ReferencePersistentClient,SnapshotLimit
from dcatpfi_tools.reference_host.session import ReferenceSession
import test_persistent_product_host as host_fixture
from demoncat.runtime.vllm_ascend.worker_extension import external_persistent_runtime as v2

class ReferenceStoreTests(unittest.TestCase):
    def test_proven_frame_skip_is_recorded_without_failed_injection(self):
        with tempfile.TemporaryDirectory() as root:
            state=ControlState(EvidenceStore(root,owner='owner',mechanism='18.api_half',rank_count=2))
            rows=[dict(rank=r,coverage={k:0 for k in COUNTERS},bytes_restored=True,
                       status='NOT_INJECTED',injection_complete=False,reasons=['MULTI_REQUEST_FRAME_OUTSIDE_SINGLE_REQUEST_SITE']) for r in range(2)]
            state.append(dict(request_id='actual-request',ranks=rows))
            self.assertIsNone(state.first_failure)
            self.assertEqual(state.recent[-1]['skipped_reasons'],rows[0]['reasons'])
            rows[1]['bytes_restored']=False
            state.append(dict(request_id='unproven-request',ranks=rows))
            self.assertIsNotNone(state.first_failure)
            state.store.suspend()
    def test_empty_complete_cursor_is_zero_but_missing_rank_is_unknown(self):
        from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
        with tempfile.TemporaryDirectory() as root:
            c=ReferenceProductClient(Mock(),FaultConfig(18,'api_half'),profile='norm',operator='trusted',run_canary=Mock(),drain=Mock(),evidence_root=root)
            c.members=[{'rank':0},{'rank':1}];c._new_store()
            c._binding=Mock(return_value=[dict(rank=r,failure=None,requests=[],cursor=0,more=False) for r in range(2)])
            c._collect_status();self.assertTrue(all(r['bytes_restored'] for r in c.control.recovery_rows()))
            c.enabled=True;c._binding=Mock(side_effect=RuntimeError('MISSING_RANK'))
            with self.assertRaisesRegex(RuntimeError,'MISSING_RANK'):c.poll()
            self.assertTrue(all(r['state']=='UNKNOWN' and r['counters'] is None for r in c.status()['ranks']))
            c.control.store.suspend()
    def test_eight_ranks_thousand_requests_bounded_memory_and_exact_archive(self):
        with tempfile.TemporaryDirectory() as root:
            state=ControlState(EvidenceStore(root,owner='test-owner',mechanism='18.api_half',rank_count=8,segment_bytes=32768))
            sink=EvidenceRequests(state);sizes=[];memory=[];snapshots=[];tracemalloc.start()
            try:
                for i in range(1000):
                    rows=[dict(rank=r,coverage={k:0 if k=='failed' else 1 for k in COUNTERS},bytes_restored=True,sites=[dict(evidence='x'*64)]) for r in range(8)]
                    sink.append(dict(request_id=str(i),ranks=rows))
                    if i in (99,499,999):
                        view=state.view(enabled=True,mode='PRODUCT_REGISTERED',environment_status='VERIFIED_ENVIRONMENT',qualified=True)
                        sizes.append(len(encoded(view)));gc.collect();memory.append(tracemalloc.get_traced_memory()[0]);snapshots.append(tracemalloc.take_snapshot())
                self.assertLess(max(sizes),LIMIT);self.assertEqual(len(state.recent),32)
                if memory[-1]-memory[0]>=512*1024:print('MEMORY_DIFF='+repr(snapshots[-1].compare_to(snapshots[0],'lineno')[:8]))
                self.assertLess(memory[-1]-memory[0],512*1024)
                self.assertTrue(all(r['bytes_restored'] and r['coverage']['applied']==1000 for q in sink for r in q['ranks']))
                # Exercise the installed ProductClient clean gate against the
                # complete cumulative proof, not merely a file-close helper.
                from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
                from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
                from test_product_review import receipt as example
                client=ProductClient(Mock(),FaultConfig(18,'api_half'),profile='18',operator='test',run_canary=Mock(),drain=Mock())
                client.requests=sink;client.bound=True;client.enabled=True;client.baseline=[{'hash':'a'}]*8;client.canary_evidence={}
                original=example()['scopes'][0]['disable']['cleanup']
                def action(name):
                    from copy import deepcopy
                    rows=[deepcopy(original[name][0]) for _ in range(8)]
                    for rank,row in enumerate(rows):row['worker']['rank']=rank
                    return rows
                client._all=action;client._collect_status=Mock();client._binding=Mock()
                client._canary=lambda:[{'observations':[{'output':{'hash':'a'},'all_finite':True}]} for _ in range(8)]
                self.assertTrue(client.disable()['recovery']['restored'])
                receipt=state.view(enabled=False,mode='PRODUCT_REGISTERED',environment_status='VERIFIED_ENVIRONMENT',qualified=True,recovery={'restored':True})
                archive=state.store.close(receipt);self.assertEqual(archive['sha256'],sha_file(archive['path']))
                records=[json.loads(l) for l in (state.store.path/'records.jsonl').read_text().splitlines()]
                self.assertEqual(len(records),8000)
                for line in (state.store.path/'segments.jsonl').read_text().splitlines():
                    segment=json.loads(line);p=state.store.path/segment['path']
                    self.assertLessEqual(p.stat().st_size,32768);self.assertEqual(sha_file(p),segment['sha256'])
                self.assertLess(len(encoded(page(state.store.path,rank=7))),100000)
                print('REFERENCE_8x1000='+json.dumps(dict(query_bytes=sizes,retained_memory_bytes=memory,records=len(records),archive_sha256=archive['sha256'])))
            finally:state.store.suspend();tracemalloc.stop()
    def test_unknown_never_zero_and_first_failure_retained(self):
        with tempfile.TemporaryDirectory() as root:
            s=ControlState(EvidenceStore(root,owner='o',mechanism='m',rank_count=2));s.known_empty([0]);s.unknown([1],'first');s.unknown([1],'second')
            v=s.view(enabled=True,mode='x',environment_status='UNKNOWN',qualified=False)
            self.assertIsNone(v['ranks'][1]['counters']);self.assertFalse(v['counts']['complete']);self.assertEqual(v['first_failure']['message'],'first')
    def test_rotation_retains_active_and_unexported_B_C(self):
        with tempfile.TemporaryDirectory() as root:
            allstores=[]
            for label in ('active','B','C','normal'):
                store=EvidenceStore(root,owner=label,mechanism='m',rank_count=1);store.append(0,{'value':label})
                if label!='active':store.protect(label);store.close({'restored':label!='C'})
                allstores.append(store)
            removed=rotate(root,keep_sessions=0,max_bytes=0)
            self.assertEqual(removed,[allstores[-1].path.name]);self.assertTrue(all(s.path.exists() for s in allstores[:3]))
            export_archive(allstores[1].path,Path(root)/'export.tar.gz');rotate(root,keep_sessions=0,max_bytes=0)
            self.assertFalse(allstores[1].path.exists());self.assertTrue(allstores[2].path.exists())
            allstores[0].close({})

class ReferencePersistentTests(unittest.TestCase):
    setUp=host_fixture.PersistentHostTests.setUp
    worker=host_fixture.PersistentHostTests.worker
    resolve=host_fixture.PersistentHostTests.resolve
    failure_client=host_fixture.PersistentHostTests.failure_client
    def client(self,size=2):
        old=host_fixture.PersistentHostTests.client(self,size);self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        c=ReferencePersistentClient(old.executor,old.config,operator='trusted',ingress=old.ingress,
            run_canary=old.run_canary,canary_request=old.canary_request,control_boundary=old.control_boundary,evidence_root=self.tmp.name)
        c.attach();self.addCleanup(lambda:c.control.store.suspend());return c
    def test_one_rank_failure_poll_recovers_B(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable();state=self.fail_states[1];state.begin_write('w');state.complete_write('w');state.fail(ValueError('proof missing'),'operator_post',resumable=True)
            result=c.poll()
        self.assertFalse(result['enabled']);self.assertFalse(c.bound);self.assertTrue(c.recovery['restored'])
        self.assertEqual([r['classification'] for r in c.model_failure['ranks']],['B','B'])
        self.assertTrue(c.readiness()['ready']);self.assertEqual(c.control.store.metadata['classification'],'B')
        self.assertEqual(json.loads((c.control.store.path/'recovery.json').read_bytes())['recovery_state'],'B')
        session=ReferenceSession({'external.scale':c},authorize_operator=lambda *a:True);session.active=c
        with patch.object(c,'disable',side_effect=AssertionError('do not repeat recovery')):
            cleaned=session.dispatch(dict(schema='demoncat.product.cli.v1',action='disable'),principal=0)
        self.assertEqual(cleaned['exit_code'],0,cleaned);self.assertIsNone(session.active)
    def test_unpolled_failure_clean_classifies_without_query(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable();state=self.fail_states[1];state.begin_write('w');state.complete_write('w');state.fail(ValueError('proof missing'),'operator_post',resumable=True)
            with patch.object(c,'poll',side_effect=AssertionError('no query')):c.disable()
        self.assertEqual([r['classification'] for r in c.model_failure['ranks']],['B','B'])
        self.assertTrue(c.recovery['restored']);c.detach()
    def test_unresumable_clean_keeps_C_and_blocks_detach(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable();self.fail_states[1].fail(ValueError('unsafe'),'collective',resumable=False);c.disable()
        self.assertTrue(c.model_failure['recovery_required']);self.assertFalse(c.readiness()['ready'])
        with self.assertRaisesRegex(RuntimeError,'INGRESS_REMAINS_CLOSED'):c.detach()
    def test_backend_disconnect_still_quarantines(self):
        host_fixture.PersistentHostTests.test_backend_disconnect_without_provider_error_cannot_admit_next_request(self)
    def test_persistent_failed_poll_marks_previous_counts_unknown(self):
        c=self.client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable();c.control.known_empty([0,1])
            with patch.object(c,'_all',side_effect=RuntimeError('RANK_UNREACHABLE')):result=c.poll()
        self.assertTrue(result['recovery_required']);self.assertFalse(result['counts']['complete'])
        self.assertTrue(all(r['counters'] is None for r in result['ranks']))
    def test_snapshot_budget_rejects_query_but_clean_has_no_query_dependency(self):
        c=self.client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable();c.snapshot_bytes={0:c.snapshot_limit,1:c.snapshot_limit}
            session=ReferenceSession({'external.scale':c},authorize_operator=lambda *a:True);session.active=c
            request=dict(schema='demoncat.product.cli.v1',action='status')
            result=session.dispatch(request,principal=0);self.assertEqual(result['exit_code'],5);self.assertTrue(result['clean_available'])
            with patch.object(c,'poll',side_effect=AssertionError('clean may not query')):
                result=session.dispatch(dict(request,action='disable'),principal=0)
            self.assertEqual(result['exit_code'],0,result);self.assertTrue(c.recovery['restored']);self.assertIsNone(session.active)
            self.assertEqual(sha_file(result['detach']['evidence_archive']['path']),result['detach']['evidence_archive']['sha256'])
    def test_warning_and_wrong_mechanism_do_not_mutate(self):
        c=self.client();c.snapshot_bytes={0:int(.71*c.snapshot_limit),1:1}
        self.assertTrue(c.status()['persistent_snapshot']['warning'])
        session=ReferenceSession({'external.scale':c},authorize_operator=lambda *a:True);session.active=c
        with patch.object(c,'disable',side_effect=AssertionError('must not close')):
            result=session.dispatch(dict(schema='demoncat.product.cli.v1',action='disable',mechanism='other'),principal=0)
        self.assertEqual(result['exit_code'],4)

    def test_close_reply_growth_is_not_a_user_request(self):
        c=self.client()
        c._observe_snapshot(0,'query',{'payload':'x'*100},None)
        c._observe_snapshot(0,'query',{'payload':'x'*200},None)
        self.assertEqual(c.max_growth[0],100)
        c._observe_snapshot(0,'disable',{'payload':'x'*2000},None)
        self.assertEqual(c.max_growth[0],100)
        self.assertGreater(c.snapshot_bytes[0],2000)

if __name__=='__main__':unittest.main()
