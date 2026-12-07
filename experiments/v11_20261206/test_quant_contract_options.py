import unittest
import types
from unittest.mock import patch
import torch
from fault_injection.b3.quant_contract_join import DQ, QMM
from fault_injection.b3.quant_contract_observer import actual_options


class QuantOptionsTests(unittest.TestCase):
    def test_real_dispatch_options_join_without_replay_or_rng_change(self):
        import fault_injection.b3.quant_contract_observer as module
        runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['a'],req_id_to_index={'a':0}))
        observer=module.QuantObserver(torch.nn.Identity(),runner,rank=0)
        x=torch.arange(8,dtype=torch.float32).reshape(2,4);weight=torch.ones(4,3)
        expected=(x@weight).to(torch.bfloat16);rng=torch.random.get_rng_state().clone()
        with patch.object(module,'OBSERVED_SCHEMAS',(str(torch.ops.aten.mm.default._schema),
                                                    str(torch.ops.aten._to_copy.default._schema))):
            with observer.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'a':2}),),{}):
                output=(x@weight).to(torch.bfloat16)
        self.assertTrue(torch.equal(output,expected))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertEqual(observer.errors,[])
        calls=[e for e in observer.events if e['kind']=='operator']
        self.assertEqual(len(calls),2)
        self.assertTrue(all(e['actual_options_complete'] for e in calls))
        self.assertEqual(calls[1]['actual_options']['dtype'],'torch.bfloat16')
        self.assertEqual(calls[1]['actual_option_sources']['dtype'],'provided')

    def test_actual_enum_and_omitted_default_have_distinct_provenance(self):
        x=torch.ones(3,8)
        result=actual_options(torch._C.parse_schema(DQ),(x,),{'dst_type':1})
        self.assertEqual(result['actual_options']['dst_type'],'torch.int8')
        self.assertEqual(result['actual_raw_options']['dst_type'],1)
        self.assertEqual(result['actual_option_sources']['dst_type'],'provided')
        self.assertEqual(result['actual_option_sources']['quant_mode'],'omitted_schema_default')
        self.assertEqual(result['actual_options']['quant_mode'],'pertoken')

    def test_unreviewed_enum_duplicate_missing_and_unknown_arguments_refuse(self):
        s=torch._C.parse_schema(DQ);x=torch.ones(1)
        for args,kwargs in [((x,),{'dst_type':999}),((x,),{'input':x}),
                            ((),{'dst_type':1}),((x,),{'new_argument':1})]:
            with self.assertRaises(ValueError):actual_options(s,args,kwargs)

    def test_qmm_actual_output_dtype_matches_observed_image_conversion(self):
        x=torch.ones(1)
        r=actual_options(torch._C.parse_schema(QMM),(x,x,x),{'output_dtype':15,'pertoken_scale':x})
        self.assertEqual(r['actual_options']['output_dtype'],'torch.bfloat16')
        self.assertEqual(r['actual_raw_options']['output_dtype'],15)
        self.assertEqual(r['actual_option_sources']['pertoken_scale'],'provided')
        self.assertEqual(r['actual_option_sources']['bias'],'omitted_schema_default')


if __name__=='__main__':unittest.main()
