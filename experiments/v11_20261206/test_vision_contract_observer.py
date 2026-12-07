import types
import unittest
import torch
from fault_injection.b3.vision_contract_observer import VisionObserver,SCHEMAS

class VisionObservationTests(unittest.TestCase):
    def test_actual_conv_options_outputs_and_removal(self):
        module=torch.nn.Conv3d(3,2,(2,16,16),stride=(2,16,16)).eval()
        runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['image'],req_id_to_index={'image':0}))
        x=torch.randn(4,3,2,16,16);before=module(x);weight=module.weight.detach().clone()
        o=VisionObserver(module,runner,rank=0,max_events=1000,max_bytes=1024*1024)
        o.install_targets({'patch':module})
        try:
            with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'image':10}),),{}):
                actual=module(x);consumer=actual.flatten(2).transpose(1,2)+1
        finally:o.remove()
        self.assertTrue(torch.equal(before,actual));self.assertTrue(torch.equal(weight,module.weight))
        self.assertEqual(o.errors,[]);self.assertFalse(o.truncated)
        calls=[e for e in o.events if e['kind']=='operator' and e['schema'] in SCHEMAS]
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0]['actual_options']['stride'],[2,16,16])
        self.assertEqual(calls[0]['actual_options']['padding'],[0,0,0])
        self.assertEqual(calls[0]['actual_options']['groups'],1)
        self.assertEqual(calls[0]['module_stack'],['patch'])
        self.assertEqual(len([e for e in o.events if e['kind']=='vision_begin']),1)
        self.assertEqual(len([e for e in o.events if e['kind']=='module_output']),1)
        self.assertFalse(module._forward_hooks);self.assertFalse(module._forward_pre_hooks)
        self.assertTrue(torch.equal(module(x),before))
        from fault_injection.b3.vision_contract_join import review_pages
        from fault_injection.b3.environment import fingerprint
        import copy
        pages=[o.page(0,256)]
        self.assertEqual(len(review_pages(pages,['patch'])['calls']),1)
        for defect in ('options','consumer','target'):
            changed=copy.deepcopy(pages)
            if defect=='options':
                next(e for e in changed[0]['events'] if e['kind']=='operator' and e['schema'] in SCHEMAS)['actual_options']['groups']=2
            elif defect=='consumer':
                next(e for e in changed[0]['events'] if e['kind']=='operator' and e['name']=='aten::add')['schema']='aten::unknown_read(Tensor self) -> Tensor'
            changed[0]['sha256']=fingerprint({k:v for k,v in changed[0].items() if k!='sha256'})
            with self.assertRaises(ValueError):review_pages(changed,['missing'] if defect=='target' else ['patch'])

if __name__=='__main__':unittest.main()
