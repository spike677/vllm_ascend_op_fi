"""Separate source scheduler membership from physical expert destination."""
from copy import deepcopy
import unittest

from tools.service_validation.source_batches import source_domains


def pair():
    frames = [dict(runner='vllm.v1.worker.gpu.model_runner',profile=False,
                   dummy=False,total=2,counts=c,requests=r)
              for c,r in (([1,1],['a','b']), ([2],['c']))]
    rows = []
    for f in frames:
        first = dict(role='w13', consumer_reads=1, changed=1,codes=1,scales=1,
            domains=[dict(engine=0, members=2, tokens=2, local=1, scale_bits=10001,
                          changed=1, codes=1, scales=1),
                     dict(engine=1, members=1, tokens=2, local=1, scale_bits=None,
                          changed=0, codes=0, scales=0)])
        rows.append(dict(step=1,extent=2,returned=2,frame=f,
                        ids=[[0],[1],[0],[1]],reads=[first,dict(role='w2', changed=0)]))
    return rows


class DomainProof(unittest.TestCase):
    def inspect(self, records):
        return source_domains(records,[5,2],[[0],[1]],1)

    def test_disjoint_experts_do_not_split_source(self):
        x,y=self.inspect(pair())
        self.assertTrue(x['disjoint'])
        self.assertEqual((x['requests'],x['routed'],x['changed']), (2,[1,1],2))
        self.assertEqual((y['requests'],y['changed'],y['scale']), (1,0,None))

    def test_pair_of_single_request_engines_is_not_a_batch(self):
        a=pair()
        a[0]['frame']=deepcopy(a[1]['frame'])
        with self.assertRaisesRegex(ValueError,'EP_SHARED_BATCH'):
            self.inspect(a)

    def test_owner_and_gate_identity(self):
        a=pair()
        a[1]['ids'][1]=[0]
        with self.assertRaisesRegex(ValueError,'DOMAIN_STEP'):
            self.inspect(a)
        a[0]['ids'][1]=[0]
        with self.assertRaisesRegex(ValueError,'DOMAIN_FANOUT'):
            self.inspect(a)

    def test_a_source_scale_must_match_at_both_destinations(self):
        a=pair()
        a[1]['reads'][0]['domains'][0]['scale_bits']+=1
        with self.assertRaisesRegex(ValueError,'EP_SHARED_SCALE'):
            self.inspect(a)

    def test_invisible_fused_source(self):
        a=pair()
        a[0]['reads'][1]['changed']=1
        with self.assertRaisesRegex(ValueError,'DOMAIN_STEP'):
            self.inspect(a)
