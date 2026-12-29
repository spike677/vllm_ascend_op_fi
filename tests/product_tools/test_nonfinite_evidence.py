"""Check failure modes of the A2 projection-output proof without a device."""
from copy import deepcopy
import unittest

from tools.service_validation import nonfinite as ev


def record(rank, count):
    return dict(role='projection_output', reader=ev.SHARED, mode='output_inf', gain=1,
                first_failure=None, rejected=0, missing=0, persistent_writes=0, persistent_sha256=[],
                membership_sha256='3'*64, readers=2*count, steps=count,
                attempts=dict(consumed=count, hits=count, attempts=count, skips=0, failed=0),
                batches={'2-multi':count}, skipped={},
                nonfinite=dict(member=rank, members=[0,1], layout=ev.DP, stage='projection_output',
                               received_rows=2*count, changed=2*count, joined=count))


class OutputEvidence(unittest.TestCase):
    def test_actual_replay_sources(self):
        d=record(0,1)
        other=ev.V41_SITE.replace('layers.3.','layers.0.')
        info=dict(steps=1,rows=2,scheduled=510,valid=190,shape=[190,5120],
                  selected=[127,189],logical=[447,509],reduction_input_verified=True,
                  add_feature_exact=True)
        d['nonfinite']['origins']={other+'/compact':info}
        ev.observed(d,0,True)
        for field,value in [('rows',1), ('steps',2), ('logical',[447,510]), ('selected',[127,190]),
                            ('reduction_input_verified',False), ('add_feature_exact',False)]:
            bad=deepcopy(d)
            bad['nonfinite']['origins'][other+'/compact'][field]=value
            with self.assertRaises(ValueError):
                ev.observed(bad,0,True)
        d['nonfinite']['origins']={other+'/full':info}
        with self.assertRaises(ValueError):
            ev.observed(d,0,True)

    def test_repeated_hits_required(self):
        a={i:record(i,1) for i in (0,1)}
        b={i:record(i,2) for i in (0,1)}
        result=ev.wave(b,a,micro=True)
        self.assertEqual(result['by_rank'][1]['received'],2)
        self.assertFalse(result['intermediate_overflow_proven'])
        with self.assertRaisesRegex(ValueError, 'OUTPUT_CALLS'):
            ev.wave(b,b,micro=True)

    def test_missing_consumer(self):
        for key, value in [('member',0),('received_rows',0),('layout','other'),('changed',1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                data={i:record(i,1) for i in (0,1)}
                data[1]['nonfinite'][key]=value
                ev.wave(data,{0:{},1:{}},micro=True)

    def test_disjoint_requests(self):
        data={i:record(i,1) for i in (0,1)}
        data[1]['membership_sha256']='4'*64
        with self.assertRaisesRegex(ValueError, 'OUTPUT_MEMBERSHIP'):
            ev.wave(data,{0:{},1:{}},micro=True)

    def test_two_ranks_one_tail_each(self):
        data={i:record(i,1) for i in (0,1)}
        proof={str(i):{'a':dict(step=3, valid=[3,7], logical=[125,250], rows=8, width=5120,
                                shard_rows=4, active=8, offset=4*i, local=[3],
                                before='1'*64,after='2'*64)} for i in (0,1)}
        ev.cross_samples(proof,data,True)
        for key,value in [('offset',0),('local',[]),('logical',[124,250]),('before','3'*64)]:
            sample=deepcopy(proof)
            sample['1']['a'][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                ev.cross_samples(sample,data,True)

    def test_full_output_not_just_the_nan_count(self):
        recipe=dict(name=ev.NAME, role='projection_output',mode='output_inf',handler='output_inf',
                    gain=1,consumer=ev.HEAD,semantic_version='3.0.0',scope=ev.HEAD_SITE)
        sample=dict(width=124160,rows=2,valid=[1],valid_rows=1,changed=1,feature=0,
                    original_finite=True,positive_infinity=True,nontarget_exact=True,
                    finite_operands=True,before='1'*64,after='2'*64,original='3'*64,
                    received='4'*64,sent='4'*64,hidden='5'*64,weight_row='6'*64,
                    global_column=124160,k=2048,absolute_product_sums=[50.89])
        def check(x):
            return ev.samples(recipe,{'1':dict(step=1,read=x)},[],1)
        self.assertTrue(check(sample))
        for k,v in [('global_column',0),('original_finite',False),('changed',2),
                    ('sent','0'*64),('valid',[2]),('nontarget_exact',False),
                    ('absolute_product_sums',[float('inf')])]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                check(dict(sample,**{k:v}))
