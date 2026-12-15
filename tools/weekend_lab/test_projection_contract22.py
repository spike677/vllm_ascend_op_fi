"""Exercise non-default parameters so a duplicated numerical literal cannot pass."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import torch

from fault_injection.b3.primitives import weight_requant, activation_quant
from fault_injection.b3.quant_squeeze import Span, Squeeze, transform
from fault_injection.b3.service_catalogue import CONTRACTS, describe
from fault_injection.b3.service_projection import PersistentOperands, Projection, transform_projection
from fault_injection.b3.service_worker import RECIPES


class ContractSource(unittest.TestCase):
    def setUp(self):
        self.x=torch.tensor([[.25,1.5,-2.75,9.25],[1.25,-.75,-.25,6.75],[.25,-1.,3.,2.]])
        self.s=torch.tensor([.5,.25,1.])
        self.q=(self.x/self.s[:,None]).round().to(torch.int8)
        self.spans=[Span('one',0,1),Span('two',1,2)]

    def test_runtime_and_description(self):
        self.assertEqual(set(RECIPES),set(CONTRACTS))
        for name,c in CONTRACTS.items():
            spec=RECIPES[name]
            self.assertEqual((c.mode,c.gain),(spec.mode,spec.gain))
            self.assertEqual(describe(name)['gain'],spec.gain)
            self.assertNotIn('{gain}',describe(name)['relation'])

    def test_temporary_gain(self):
        for mode,gain,label in [('saturation',.5,'1/2'),('transfer',.25,'1/4'),
                                ('requant',3,'3'),('requant_scale',4,'4')]:
            name,=[k for k,c in CONTRACTS.items() if c.mode==mode]
            c=replace(CONTRACTS[name],gain=gain)
            with self.subTest(mode=mode),patch.dict(CONTRACTS,{name:c}):
                self.assertIn(label,describe(name)['relation'])
                spec=replace(RECIPES[name],gain=gain)
                op=transform if isinstance(spec,Squeeze) else transform_projection
                codes,scales,skip=op(self.x,self.q,self.s,self.spans,spec)
                self.assertIsNone(skip)
                expected_s=self.s.clone()
                expected_q=self.q.clone()
                if mode!='requant':
                    expected_s[:2]*=gain
                if mode!='transfer':
                    x=self.x[:2]*(gain if mode=='requant' else 1)
                    expected_q[:2]=torch.round(x/expected_s[:2,None]).clamp(-128,127).to(torch.int8)
                self.assertTrue(torch.equal(codes,expected_q))
                self.assertTrue(torch.equal(scales,expected_s))
                if mode in ('saturation','requant'):
                    default=activation_quant(self.x[:2],self.s[:2],mode)
                    self.assertTrue(torch.equal(default[0],expected_q[:2]))
                    self.assertTrue(torch.equal(default[1],expected_s[:2]))

    def test_persistent_gain_and_undo(self):
        for mode,gain in (('weight',5),('weight_scale',3)):
            name,=[k for k,c in CONTRACTS.items() if c.mode==mode]
            item=SimpleNamespace(weight=torch.tensor([[-128,122,126],[0,6,1]],dtype=torch.int8),
                                weight_scale=torch.tensor([.25,.5,1.25],dtype=torch.bfloat16))
            item.weight_scale_fp32=item.weight_scale.float()
            before={k:t.clone() for k,t in vars(item).items()}
            ptrs={k:t.data_ptr() for k,t in vars(item).items()}
            with self.subTest(mode=mode),patch.dict(CONTRACTS,{name:replace(CONTRACTS[name],gain=gain)}):
                self.assertIn(str(gain),describe(name)['relation'])
                persistent=PersistentOperands(item,replace(RECIPES[name],gain=gain))
                persistent.install()
                persistent.verify()
                if mode=='weight':
                    expected=(before['weight'].int()+5).clamp(-128,127).to(torch.int8)
                    self.assertTrue(torch.equal(expected,item.weight))
                    self.assertTrue(torch.equal(weight_requant(before['weight']),expected))
                    self.assertTrue(torch.equal(item.weight_scale,before['weight_scale']))
                else:
                    self.assertTrue(torch.equal(item.weight,before['weight']))
                    self.assertTrue(torch.all(item.weight_scale==3.75))
                    self.assertTrue(torch.equal(item.weight_scale_fp32,item.weight_scale.float()))
                persistent.restore()
                self.assertTrue(all(t.data_ptr()==ptrs[k] and torch.equal(t,before[k])
                                    for k,t in vars(item).items()))

    def test_unusable_strength(self):
        for mode,gain in [('floor_fixed',2),('previous',.5),('transfer',0),('transfer',True),
                          ('weight',1.25),('weight',256),('weight_scale',float('inf')),
                          ('requant',float('nan')),('saturation',2)]:
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                Projection(mode,gain)
