import unittest
from types import SimpleNamespace as N
import torch
from tools.effect_raw_observer import ModelEffectObserver
from tools.effect_service_cache import save,restore,release


class ServiceCache(unittest.TestCase):
    def fixture(self):
        runner=N(model=object());worker=N(rank=0,model_runner=runner)
        o=ModelEffectObserver(runner,owner='baseline',rank=0)
        o.statistics.baseline('request:0',torch.arange(8,dtype=torch.float32),prefix_sha256='a'*64,reference_token=7)
        o.reference={'request':[7]};o.prompts={'request':{'prompt_token_ids':[1],'image_identifiers':[]}}
        return worker,o

    def test_one_cpu_baseline_survives_three_collectors_then_is_released(self):
        w,o=self.fixture();record=save(w,'fixed',o)
        self.assertEqual(record['retained_tensor_bytes'],0);self.assertEqual(record['service_cache_bytes'],32)
        baseline=w._effect_service_cache['fixed']['saved']['request:0'][0]
        for owner in ('a','b','b'):
            observer=ModelEffectObserver(w.model_runner,owner=owner,rank=0)
            restore(w,'fixed',observer)
            self.assertIs(observer.statistics.saved['request:0'][0],baseline)
            observer.reference['request'].append(99)
            observer.close()
            self.assertEqual(w._effect_service_cache['fixed']['references']['request'],[7])
            self.assertTrue(torch.equal(baseline,torch.arange(8,dtype=torch.float32)))
        self.assertEqual(release(w)['service_cache_bytes'],0);self.assertFalse(hasattr(w,'_effect_service_cache'))

    def test_wrong_model_duplicate_key_and_active_observer_rejected(self):
        w,o=self.fixture();save(w,'fixed',o)
        fresh=ModelEffectObserver(w.model_runner,owner='new',rank=0)
        with self.assertRaisesRegex(ValueError,'ALREADY_EXISTS'):save(w,'fixed',fresh)
        w.model_runner.model=object()
        with self.assertRaisesRegex(ValueError,'MODEL_CHANGED'):restore(w,'fixed',fresh)
        w._effect_raw=fresh
        with self.assertRaisesRegex(ValueError,'STILL_ACTIVE'):release(w)
        del w._effect_raw;release(w)
