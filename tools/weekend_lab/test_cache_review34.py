"""Independent counter, scope and later-read counterexamples, no NPU."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from cache_review34 import q4_wave,q4_samples,READER
from service_trial21 import CACHE_NAMES,CACHE_WHEEL,reviewed_scope,cache_check,load_targets,QSA_PATH


class Audit(unittest.TestCase):
    def report(self):
        return dict(role='main_cache',mode='misdirect_k',reader=READER,first_failure=None,missing=0,
                    attempts=dict(hits=1,attempts=3,consumed=3,failed=0,skips=2),steps=4,readers=3,
                    main_writes=dict(independent=3),gbsa=dict(out=3),batches={'1-single':3},
                    cache=dict(writers=3,prefill_only=1,current_visible=3,changed=1,read_misdirected=1))

    def test_only_reviewed_window(self):
        for op in ('roles','roles-measure','roles-load'):
            self.assertEqual(reviewed_scope(dict(sha256=CACHE_WHEEL),dict(model='q4',operation=op)),set(CACHE_NAMES))
            with self.assertRaises(ValueError):
                reviewed_scope(dict(sha256=CACHE_WHEEL),dict(model='v41',operation=op))
        self.assertEqual(load_targets(CACHE_WHEEL),CACHE_NAMES)

    def test_earlier_hits_insufficient(self):
        report=self.report()
        self.assertEqual(q4_wave(report,{})['read_misdirected'],1)
        for old in (report,dict(cache={'read_misdirected':1}),dict(cache={'changed':1})):
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                q4_wave(report,old)
        for k,v in [('gbsa',{}),('first_failure','QSA_STATE'),('readers',1),('main_writes',{'lightning_v2':3})]:
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                q4_wave(dict(report,**{k:v}),{})

    def test_wrong_page_wrong_code(self):
        r=dict(page=1,slot=132,position=4,next_slot=133,next_position=5,request_slot=0,
               key='a'*64,source='b'*64,value='c'*64)
        ref=dict(key=r['key'],gain=16,elements=256,changed=4,saturated=2,scale=0.01,distinct=3)
        args=dict(consumer=READER,gain=16,semantic_version='2.0.0',mode='key_post_int4')
        def run(edge):
            return q4_samples(args,{'1-single':dict(step=3,output='0'*64,reads=[edge])})
        run(dict(r,reference=ref))
        for edge in (dict(r,reference=dict(ref,key='d'*64)),dict(r,reference=ref,page=2)):
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                run(edge)
        args.update(gain=1,mode='misdirect_k')
        dst=dict(r,key=r['source'],source=r['key'],position=3,slot=131)
        run(dict(r,destination=dst))
        for k,v in [('key','e'*64),('request_slot',1),('next_slot',130),('position',1)]:
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                run(dict(r,destination=dict(dst,**{k:v})))

    def test_actual_digest_and_shards(self):
        from fault_injection.b3.service_qsa_cache import SOURCES
        branch=dict(consumer=READER,qsa=QSA_PATH,hot=False,parent_fused=False,fuse_indexer=False,
                    page_size=128,compress_ratio=4,writers=['independent','lightning_v2'],
                    cache_sources=deepcopy(SOURCES))
        replica=dict(dtype='torch.bfloat16',shape=[6,128,1,256],key=[32768,256,256,1],value=[32768,256,256,1])
        group={str(i):dict(reason='ValueError SERVICE_READ_ONLY',role='main_cache',
                   site='language_model.model.layers.3.self_attn',method='QsaCache',witness='a'*64,
                   dispatch=branch,replica=replica,ownership=dict(layout='q_k_heads',
                   q=[i*8,8*(i+1)],kv=[i,i+1],dim=256)) for i in (0,1)}
        cache_check(group,False)
        for data in ({'0':group['0']},{'0':group['0'],'1':group['0']}):
            with self.assertRaises(ValueError):
                cache_check(data,False)
        for k,v in (('hot',True),('cache_sources',{}),('compress_ratio',8)):
            with patch.dict(branch,{k:v}):
                with self.assertRaises(ValueError):
                    cache_check(group,False)
