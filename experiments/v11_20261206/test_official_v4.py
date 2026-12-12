from types import SimpleNamespace as Obj
import unittest
import torch
from fault_injection.b3.official_v4 import reviewed,environment,IMAGE,MODEL,TP,ENTRY,LOGITS
from fault_injection.b3.unreviewed_path import UnreviewedPath


class OfficialV4(unittest.TestCase):
    def test_explicit_trial_only(self):
        self.assertIsNone(reviewed(IMAGE+'0'))
        r=reviewed(IMAGE)
        roles=r['model_role_wiring'][MODEL]
        self.assertEqual(set(roles),{TP,LOGITS})
        self.assertEqual(roles[TP]['reviewed_internal_names'],[ENTRY])
        self.assertEqual(roles[LOGITS]['reviewed_internal_names'],['generic.logits.random'])
        for k in roles:
            self.assertEqual(len(roles[k]['conditions']),5)
            self.assertIs(r['roles'][k]['qualification_granted'],False)

    def test_block_unreviewed_branches(self):
        p=Obj(tensor_parallel_size=8,data_parallel_size=1,pipeline_parallel_size=1,enable_expert_parallel=True,
              enable_dbo=False,prefill_context_parallel_size=1,decode_context_parallel_size=1)
        cfg=Obj(parallel_config=p,model_config=Obj(enforce_eager=True,dtype=torch.bfloat16),
                scheduler_config=Obj(async_scheduling=False),cache_config=Obj(enable_prefix_caching=False))
        environment(cfg)
        for obj,key,bad in ((p,'tensor_parallel_size',2),(p,'data_parallel_size',4),(p,'enable_dbo',True),
            (p,'enable_expert_parallel',False),(cfg,'speculative_config',Obj()),(cfg.model_config,'enforce_eager',False),
            (cfg.cache_config,'enable_prefix_caching',True),(cfg.scheduler_config,'async_scheduling',True)):
            old=getattr(obj,key,None)
            setattr(obj,key,bad)
            with self.assertRaises(UnreviewedPath):environment(cfg)
            setattr(obj,key,old)
