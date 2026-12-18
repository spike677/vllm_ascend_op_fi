"""Independent word and protocol counterexamples for rank-local TP inputs."""
from copy import deepcopy
import unittest

import torch

from dcatpfi_tools.service_tp_measurement import FirstSum
from fault_injection.b3.service_tp_operand import prepare
from fault_injection.b3.service_tp_trace import sample
from tools.service_validation.tp_local_review import contrast


def operand(peak):
    source=torch.tensor([[peak, -peak, -.5, .5, 1.5, 2.5, -3.5, 0.]*16],dtype=torch.bfloat16)
    item=prepare(source,1,128,capture=FirstSum.source)
    return dict(step=1,scale_bits=item.step_fp32,send=sample(item.tensor),
                source_sample=item.source_sample,source=item.original_sha256)


class Inputs(unittest.TestCase):
    def test_shared_and_distinct(self):
        a,b=operand(127.),operand(254.)
        self.assertFalse(contrast([a,a],True)['excludes_max_shared'])
        r=contrast([a,b],True)
        self.assertTrue(r['excludes_max_shared'])
        self.assertEqual(r['ranks'][1]['outside_shared'],0)
        self.assertGreater(r['ranks'][0]['outside_shared'],0)
        self.assertEqual(sum(x['source_check']['matched'] for x in r['ranks']),128)
        for x in (a,b):
            x.pop('source_sample')
        legacy=contrast([a,b],False)
        self.assertTrue(legacy['excludes_max_shared'])
        self.assertIsNone(legacy['ranks'][0]['source_check'])
        with self.assertRaisesRegex(ValueError,'SOURCE_SCOPE'):
            contrast([a,b],True)

    def test_corruption_rejected(self):
        a=operand(127.)
        for k,value in [('peak_word',0),('peak_index',-1),('ptr',a['send']['ptr']),
                        ('peak','40000000'),('positions',[0]*64),('words',[0]*64)]:
            b=deepcopy(a)
            b['source_sample'][k]=value
            with self.subTest(k=k),self.assertRaises(ValueError):
                contrast([a,b],True)
        # The wrong send remains in the right codebook but contradicts its source.
        b=deepcopy(a)
        b['send']['words'][0]=0
        with self.assertRaisesRegex(ValueError,'SOURCE_ROUNDING'):
            contrast([a,b],True)

    def test_distinct_scales_may_have_no_discriminating_samples(self):
        a,b=operand(127.),operand(254.)
        for x in (a,b):
            x.pop('source_sample')
            x['send']['words']=[0,-32768]*32
        self.assertFalse(contrast([a,b],False)['excludes_max_shared'])
