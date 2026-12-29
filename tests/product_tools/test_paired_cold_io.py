"""CPU verification with a private test gate, no running API or equipment."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fault_injection.b3.environment import fingerprint
from tools.service_validation import paired_cold_io as io, paired_resident as review
import test_paired_recovery as sample
# Bind this fixture before any other test temporarily swaps sys.modules.
# The replay checks that the actual installed call module kept its identity.
import test_ep_resident as fixture


def provision(test,variant,view,record,origin):
    private=Path(test.enterContext(TemporaryDirectory()))/view['frontend']['run']
    private.mkdir()
    initial={'start-0':view,'resident-read.json':record,'resident-origin.json':origin,
             'open':dict(run=private.name,generation=0)}
    for name,value in initial.items():
        io.save(private/name,value)
    def override(module,key,result):
        return test.enterContext(patch.object(module,key,return_value=result))
    override(io.worker,'environment',private)
    override(io.worker,'paired_layout',('q4',2))
    override(io.worker,'scope',(variant,))
    override(io.worker,'ep_resident',True)
    override(io,'declared',fingerprint(origin))
    override(io,'installed_files',{'sha256':'b'*64})
    test.enterContext(patch.object(io,'lease',lambda *_:nullcontext(True)))
    docs,base=sample.fixture(view,record)
    def status(action,payload):
        test.assertEqual((action,payload),('status',{}))
        base.idle('here')
        return docs['here']
    test.enterContext(patch.object(io.service_socket,'call',side_effect=status))
    bodies=io.paired_routes.request_bytes(docs['route-images'])
    counters=[]
    posts=[]
    def http(port,body=None):
        test.assertEqual(port,19419)
        if body is None:
            lines=sample.metrics(3,4) if counters else sample.metrics(0,0)
            counters.append(lines)
            return '\n'.join(lines).encode()
        posts.append(sha256(body).hexdigest())
        return json.dumps(sample.responder([(bodies.index(body),body)])[0]['response']).encode()
    test.enterContext(patch.object(io,'_request',side_effect=http))
    real_save=io.save
    def barrier(path,marker):
        real_save(path,marker)
        n=len(posts)
        real_save(private/'ack-0',dict(api=0,boot=view['api_boot'],run=private.name,
            pid=view['api_pid'],inflight=0,unfinished=0,accepted=n,complete=n,failed=False,query=marker))
    test.enterContext(patch.object(io,'save',side_effect=barrier))
    return private,docs['route-images'],counters,posts


class HTTPGuard(unittest.TestCase):
    def test_http_errors_never_redirect_or_retry(self):
        with patch.object(io.http.client,'HTTPConnection') as conn:
            for bad in (8181,8182,False,0,'19419'):
                with self.assertRaisesRegex(ValueError,'PRIVATE_PORT'):
                    io._request(bad)
            conn.assert_not_called()
            response=conn.return_value.getresponse.return_value
            response.status=302
            with self.assertRaisesRegex(ValueError,'HTTP_302'):
                io._request(19419)
            conn.assert_called_once_with('127.0.0.1',19419,timeout=10)
            conn.return_value.request.assert_called_once_with('GET','/metrics')
            conn.return_value.close.assert_called_once()
            response.status=200
            response.read.return_value=b'x'*((4<<20)+1)
            with self.assertRaisesRegex(ValueError,'RESPONSE_SIZE'):
                io._request(19419)


class ColdIO(unittest.TestCase):
    def setUp(self):
        self.variant=review.W4_CODE
        self.cycle={'installed':'b'*64}
        self.view=dict(frontend=dict(run='d'*32,port=19419),api_boot='api',api_pid=123,
                       members=[9,4,12,10],identity=[dict(rank=i,boot='b'+str(i)) for i in [9,4,12,10]])
        origin={'name':self.variant}
        self.read={'summary':{'reference':fingerprint(origin)},'hold':{'operation':'old'}}
        self.proof=dict(service='d'*32,cold_receipt=fingerprint(self.read),originals_match=True,
                        release_allowed=False,counts_as_online_clean=False,recovery_proven=False,
                        pending=['old_service_exit','cache_generation','new_inference_both_engines','post_request_audit'])
        self.enterContext(patch.object(io.checks,'review_replacement',return_value=self.proof))
        self.root,self.images,self.counters,self.posts=provision(self,self.variant,self.view,self.read,origin)
        self.dest=self.root/'replacement-checks'

    def check(self):
        return io.run(self.cycle,variant=self.variant,images=self.images)

    def test_real_transport(self):
        proof=self.check()
        self.assertEqual(proof['private_inference']['complete'],[3,4])
        self.assertFalse(proof['release_allowed'] or proof['recovery_proven'])
        self.assertEqual(proof,io.replay(self.dest,self.cycle,variant=self.variant))
        with self.assertRaisesRegex(ValueError,'TRAFFIC_STARTED'):
            self.check()
        self.assertEqual((len(self.counters),len(self.posts)),(2,7))
        self.assertFalse((self.root/'isolated').exists())
        (self.dest/'choice-2.raw').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'RAW_MISMATCH'):
            io.replay(self.dest,self.cycle,variant=self.variant)

    def test_unrelated_grant_or_removed_barrier(self):
        for key in ('permit.json','start-1','hold','isolated'):
            with self.subTest(key=key),TemporaryDirectory() as scratch:
                with patch.object(io.worker,'environment',return_value=Path(scratch)/self.root.name):
                    folder=Path(scratch)/self.root.name
                    folder.mkdir()
                    for p in self.root.iterdir():
                        (folder/p.name).write_bytes(p.read_bytes())
                    (folder/key).write_bytes(b'{}')
                    with self.assertRaises(ValueError):
                        self.check()
                    self.assertFalse((folder/'replacement-checks').exists())
        self.assertEqual(self.posts,[])

    def test_failure_keeps_first_problem_and_blocks_reentry(self):
        with patch.object(io.service_socket,'call',side_effect=TimeoutError('first')):
            with self.assertRaisesRegex(TimeoutError,'first'):
                self.check()
        self.assertTrue((self.root/'isolated').is_file())
        with self.assertRaisesRegex(ValueError,'GATE_DRIFT'):
            self.check()
        self.assertEqual(self.posts,[])

    def test_wrong_generation_and_unfinished(self):
        self.check()
        ack=io.read_record(self.dest/'replacement-after-idle-ack.json')
        for change in (dict(complete=6),dict(unfinished=1),dict(accepted=8),dict(boot='old'),
                       dict(api=False),dict(failed=True),dict(inflight=1)):
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,'GATE_COUNTERS'):
                io._ack(self.view,ack['query'],dict(ack,**change),7)

class RecoveryChain(unittest.TestCase):
    def test_original_and_new_service_distinct_egress(self):
        from test_ep_recheck import cold, fresh
        from dcatpfi_tools.service_replicas import capture_id
        original=fixture.slots.startup
        async def private_boot(width):
            view=await original(width)
            view['frontend']['port']=19419
            view['operation']=capture_id(view['frontend'],'startup')
            return view
        with patch.object(fixture.slots,'startup',private_boot):
            for registry,name in ((False,review.W4_CODE),(True,review.SCALE_NAME)):
                with self.subTest(registry=registry):
                    case=fixture.ResidentCases()
                    try:
                        case.setUp()
                        prior=case.through_cli(registry,name)
                    finally:
                        case.doCleanups()
                    anchor=review.recovery_reference(prior,variant=name)
                    child=unittest.TestCase()
                    try:
                        case=fresh(child,name)
                        receipt=cold(case,anchor)
                        folder,images,counts,posts=provision(child,name,case.view,receipt,anchor)
                        proof=io.run(prior,variant=name,images=images)
                        self.assertEqual(proof,io.replay(folder/'replacement-checks',prior,variant=name))
                        self.assertEqual(proof['private_inference']['complete'],[3,4])
                        self.assertEqual([r['layers'] for r in proof['owners']],[40]*4)
                        self.assertEqual((len(counts),len(posts)),(2,7))
                        self.assertFalse(proof['release_allowed'] or proof['qualification_granted']
                                         or proof['counts_as_online_clean'] or proof['recovery_proven'])
                    finally:
                        child.doCleanups()
