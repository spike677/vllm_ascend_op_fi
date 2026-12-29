"""Cold replacement traffic cannot independently authorize release or prove a restart."""
import base64
from copy import deepcopy
import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from fault_injection.b3.environment import fingerprint
from tools.service_validation import paired_recovery as p


def metrics(a,b,reason='length',alias=None):
    return ['vllm:request_success_total{engine="%d",finished_reason="%s",model_name="%s"} %d.0'%
            (i,reason,alias or p.paired_q4.SERVED,n) for i,n in enumerate((a,b))]


def images():
    for k in range(7):
        buf=b'\x89PNG\r\n\x1a\n'+bytes([k])
        yield dict(sha256=hashlib.sha256(buf).hexdigest(),base64=base64.b64encode(buf).decode())


def responder(rows):
    out=[]
    for i,body in rows:
        ids=[5,1,2,3]
        reply=dict(object='chat.completion',id=f'test-{i}',model=p.paired_q4.SERVED,
                   usage=dict(prompt_tokens=2,total_tokens=6,completion_tokens=4,
                              prompt_tokens_details=dict(cached_tokens=0)),prompt_token_ids=[7,i],
                   choices=[dict(index=0,message=dict(content='ok'),token_ids=ids,finish_reason='length')])
        out.append(dict(index=i,input_sha256=hashlib.sha256(body).hexdigest(),tokens=ids,response=reply,
                        text='ok',reasoning=''))
    return out


def fixture(view,receipt):
    docs={'startup':[view],'resident-read':receipt,'route-images':list(images())}
    def idle(tag):
        docs[tag]=dict(exit_code=0,active_key=None,service=view['frontend']['run'],inflight=0,
                       identity=view['identity'],ranks=[dict(ok=True,rank=w['rank'],boot=w['boot'],
                       value=dict(trace=None,owner=None,report=dict(idle=True,pins=0))) for w in view['identity']])
    def read(tag,ref):
        docs[tag]=dict(api_boot=view['api_boot'],run=view['frontend']['run'],port=view['frontend']['port'],
                       path='/metrics',http=200,reference=ref,
                       lines=metrics(0,0) if '-before-' in tag else metrics(3,4))
    def infer(tag,path,requests):
        assert path==p.ENDPOINT
        docs[tag]=responder(requests)
    return docs, SimpleNamespace(doc=docs.__getitem__,started=Mock(return_value=False),
                                 idle=idle,metrics=read,infer=Mock(side_effect=infer),isolate=Mock())


class RecoveryTraffic(unittest.TestCase):
    def test_reject_unsigned_counts(self):
        pre=metrics(0,0)
        post=metrics(3,4)
        self.assertEqual(p.completed(pre,post,7),[3,4])
        for old,new in [(metrics(0,1),post),(pre,metrics(0,7)),(pre,post[:1]),(pre,post*2),
                        (pre,metrics(4,4)),(pre,metrics(3,4,alias='acceptance')),
                        (pre,metrics(3,4,'error')),(pre+metrics(0,0,'error'),metrics(2,4)+metrics(1,0,'error'))]:
            with self.subTest(old=old,new=new),self.assertRaises(ValueError):
                p.completed(old,new,7)

    def setUp(self):
        self.view=dict(frontend=dict(run='new',port=19419),api_boot='new-api',members=[9,4,12,10],
                       identity=[dict(rank=i,boot='boot'+str(i)) for i in (9,4,12,10)])
        self.docs,self.io=fixture(self.view,{'source':'one'})
        self.proof=dict(cold_receipt=fingerprint(self.docs['resident-read']),originals_match=True,
                        release_allowed=False,counts_as_online_clean=False,recovery_proven=False,
                        pending=['old_service_exit','cache_generation','new_inference_both_engines','post_request_audit'])
        stub=patch.object(p,'review_replacement',return_value=self.proof)
        stub.start()
        self.addCleanup(stub.stop)

    def test_unchanged_admission(self):
        result=p.execute(self.io,{},variant='test')
        self.assertEqual(result['pending'],['old_service_exit','cache_generation'])
        self.assertFalse(result['recovery_proven'] or result['release_allowed'] or result['counts_as_online_clean'])
        self.assertEqual(result['private_inference']['complete'],[3,4])
        self.assertEqual(result,p.replay(self.io.doc,{},variant='test'))
        self.io.infer.assert_called_once()
        self.io.isolate.assert_not_called()

    def test_missing_worker_stale_reference_source_and_request(self):
        p.execute(self.io,{},variant='test')
        for key,path,bad in [
                ('after-idle',['ranks'],self.docs['replacement-after-idle']['ranks'][:3]),
                ('before-idle',['ranks',2,'value','trace'],{}),
                ('after-idle',['identity'],[]),
                ('after-metrics',['api_boot'],'stale'),
                ('after-metrics',['reference'],'old'),
                ('before-metrics',['port'],8181),
                ('new',[2,'response','id'],'test-0'),
                ('new',[2,'response','usage','prompt_tokens_details','cached_tokens'],1),
                ('new',[4,'response','choices',0,'finish_reason'],'error')]:
            payload=deepcopy(self.docs)
            storage=payload['replacement-'+key]
            for k in path[:-1]:
                storage=storage[k]
            storage[path[-1]]=bad
            with self.subTest(key=key,path=path),self.assertRaises(ValueError):
                p.replay(payload.__getitem__,{},variant='test')

    def test_no_retry(self):
        self.io.infer.side_effect=TimeoutError('first')
        with self.assertRaisesRegex(TimeoutError,'first'):
            p.execute(self.io,{},variant='test')
        self.io.infer.assert_called_once()
        self.io.isolate.assert_called_once()

    def test_unfinished_start(self):
        self.io.started.return_value=True
        with self.assertRaisesRegex(ValueError,'STARTED'):
            p.execute(self.io,{},variant='test')
        self.io.infer.assert_not_called()
        self.io.isolate.assert_called_once()
