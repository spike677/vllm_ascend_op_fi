import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import torch
from fault_injection.b3.q4_state import Chain,TRIALS,SITE
from fault_injection.b3.recipes import RECIPES


class TestGDN(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.pool=(torch.ones((3,3,4096),dtype=torch.bfloat16),torch.ones(3,16,128,128))
        self.obj=NS(kv_cache=self.pool,prefix=SITE)
        self.rt=NS(owner='local',generation=1,recipe=dict(component='conv'),request_ids=['r'],
            sequence=10,state_scheduled={'r':100},in_step=True,effect_changes=Mock(),
            state_events=[],counts=torch.zeros(1,3,dtype=torch.int64),daily_suspended=False,failure=None)
        self.meta=NS(non_spec_state_indices_tensor=torch.tensor([1]),num_prefills=1,num_decodes=0,
            num_spec_decodes=0,non_spec_decode_metadata=NS(causal_conv1d=NS(cache_indices=torch.tensor([1]))))

    def arm(self,mode='conv'):
        self.rt.recipe['component']=mode
        c=Chain(self.rt,self.obj)
        c.leave(c.enter(self.meta),None)
        self.rt.sequence+=1
        self.rt.state_scheduled['r']=1
        self.meta.num_prefills=0
        self.meta.num_decodes=1
        return c

    def test_not_public(self):
        self.assertFalse(set(TRIALS)&set(RECIPES))

    def test_slots_and_consumption(self):
        for i,m in enumerate(('conv','ssm')):
            with self.subTest(m=m):
                self.setUp()
                c=self.arm(m)
                e=c.enter(self.meta)
                self.assertEqual(self.pool[i][1].count_nonzero(),0)
                self.assertTrue(self.pool[1-i].all() and self.pool[i][0].all() and self.pool[i][2].all())
                with self.assertRaisesRegex(ValueError,'MISSING_RECURRENT_UPDATE'):c.leave(e,torch.ones(1))
                self.pool[i][1].fill_(3)
                c.leave(e,torch.ones(1))
                self.assertEqual(self.rt.counts.tolist(),[[1,1,0]])
                self.rt.sequence+=1
                self.assertIsNone(c.enter(self.meta))
                self.assertEqual(self.pool[i][1].max(),3)

    def test_refuse_before_write(self):
        for what in ('other','swap','overlap','reserved','foreign','mixed','spec','stale','recycled','multiple'):
            with self.subTest(what=what):
                self.setUp()
                c=self.arm()
                if what=='other':
                    self.rt.request_ids=['x']
                    self.rt.state_scheduled={'x':1}
                if what=='swap':self.meta.non_spec_state_indices_tensor[0]=2
                if what=='overlap':self.meta.non_spec_decode_metadata.causal_conv1d.cache_indices[0]=2
                if what=='reserved':self.meta.non_spec_state_indices_tensor[0]=0
                if what=='foreign':self.rt.generation+=1
                if what=='mixed':self.meta.num_prefills=1
                if what=='spec':self.meta.num_spec_decodes=1
                if what=='stale':self.rt.sequence+=1
                if what=='recycled':self.pool[1][1].fill_(2)
                if what=='multiple':self.rt.request_ids.append('x')
                with self.assertRaises(ValueError):c.enter(self.meta)
                self.assertTrue(self.pool[0].all())
                self.assertEqual(self.rt.counts.sum(),0)

    def test_guard_continues_without_replay(self):
        c=self.arm()
        self.rt.owner='other'
        original=Mock(return_value=77)
        with patch.dict('sys.modules',{'vllm.forward_context':NS(get_forward_context=lambda:NS(attn_metadata={SITE:self.meta}))}):
            self.assertEqual(c.call(original,1),77)
        original.assert_called_once_with(1)
        self.assertIn('REQUEST',self.rt.failure)
        self.assertEqual(self.rt.counts.tolist(),[[0,0,1]])
