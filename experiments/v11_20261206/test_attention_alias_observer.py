import unittest
from types import SimpleNamespace as NS
import torch
import test_alias as alias_tests
from fault_injection.b3.runtime import Consumption
from fault_injection.b3.attention_contract_observer import AttentionObserver
from fault_injection.b3.attention_alias_observer import AliasProfile


class AliasObserverTests(unittest.TestCase):
    def test_actual_owned_writer_once_and_normal_consumer_are_preserved(self):
        r,module=alias_tests.AliasTests().make();r.acceptance_trace=None
        runner=NS(input_batch=NS(_req_ids=['r'],req_id_to_index={'r':0}))
        o=AttentionObserver(module,runner,rank=0)
        wrapper=module.impl.forward;original=wrapper.__kwdefaults__['_original']
        o.configure([('s',module.impl,'writer',original)],())
        o.alias_profile=AliasProfile(o,r,[('s',module.impl,wrapper)])
        o.handles.append(module.register_forward_hook(lambda mod,args,out:o.alias_profile.module_return('s',out)))
        with o.scope('execute_model',(NS(num_scheduled_tokens={'r':2}),),{}),Consumption(r):
            out=module()*2
        self.assertEqual(module.impl.calls,1)
        self.assertTrue(torch.equal(out,torch.full((2,4),6,dtype=torch.bfloat16)))
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
        self.assertFalse(r.pending);self.assertIsNone(r.alias_context)
        self.assertEqual(o.errors,[])
        end=[e for e in o.events if e['kind']=='alias_writer_end'];self.assertEqual(len(end),1)
        self.assertEqual(end[0]['proof']['base_before'],end[0]['proof']['base_after'])
        self.assertNotEqual(end[0]['proof']['base_after'],end[0]['proof']['completed_writer'])
        returned=[e for e in o.events if e['kind']=='alias_module_return'];self.assertEqual(len(returned),1)
        self.assertEqual(returned[0]['base_sha256'],end[0]['proof']['base_after'])
        self.assertFalse(o.alias_profile.completed)
        o.remove()


if __name__=='__main__':unittest.main()
