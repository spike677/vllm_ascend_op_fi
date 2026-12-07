from types import SimpleNamespace as NS
import unittest
import torch
from fault_injection.b3.kv_cache_identity import remember,check


class KVCacheIdentityTests(unittest.TestCase):
    def fixture(self):return NS(key_cache=torch.zeros(8,4,2,8,dtype=torch.bfloat16),value_cache=torch.ones(8,4,2,8,dtype=torch.bfloat16))
    def test_legal_writer_versions_do_not_invalidate_allocation(self):
        p=self.fixture();v=remember(p);p.key_cache.add_(1);p.value_cache.zero_();check(p,v)
    def test_replaced_cache_storage_or_layout_invalidates(self):
        for change in (lambda p:setattr(p,'key_cache',p.key_cache.clone()),
            lambda p:setattr(p.key_cache,'data',p.key_cache.clone()),
            lambda p:p.key_cache.resize_(4,8,2,8)):
            p=self.fixture();v=remember(p);change(p)
            with self.assertRaises(ValueError):check(p,v)
