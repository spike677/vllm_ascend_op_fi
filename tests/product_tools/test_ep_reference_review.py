import unittest
from fault_injection.b3.environment import fingerprint
from tools.service_validation.ep_reference_review import verify_order, check_size
from fault_injection.b3.service_expert_storage import footprint


class Replay(unittest.TestCase):
    def setUp(self):
        self.row=dict(start=2,stop=4,experts=4,k=2,rows=2,ids=[[2,3],[0,2]],
                      expanded=[-1,2,3,0],sizes=[2,1],local_pairs=3,
                      order=fingerprint([[1,1],[0,0],[0,1]]))

    def test_layout(self):
        self.assertEqual(verify_order(self.row),3)

    def test_cannot_use_totals_or_source_order(self):
        for kw in [dict(expanded=[0,2,3,1]),dict(expanded=[1,2,3,1]),
                   dict(sizes=[1,2]),dict(ids=[[2,3],[0,0]]),dict(start=1)]:
            with self.assertRaises(ValueError):
                verify_order(dict(self.row,**kw))

    def test_recalculate_alias_budget(self):
        name='w13_weight_scale'
        f=dict(storage=1,kind='weight_scale',offset=0,exceeds_object=True,
               dtype='torch.int64',bytes=7*2**20)
        orig=footprint([(0,name,1,f['bytes'],f['dtype'],0)])
        item=dict(orig,layout=[dict(layer=0,fields={name:f})],layers=[0],unresolved=[])
        self.assertEqual(check_size(item)['weight_scale']['oversized'],1)
        f['exceeds_object']=False
        with self.assertRaisesRegex(ValueError,'INVENTORY_FIELD'):
            check_size(item)

class Catalogue(unittest.TestCase):
    def test_include_model_and_only_routed_quantization(self):
        from tools.service_validation.ep_reference_review import w4_sources, MODEL, V41
        sources=w4_sources()
        self.assertEqual(sources[MODEL],V41[MODEL])
        self.assertIn('vllm_ascend.quantization.methods.w4a8.w4a8',sources)
        self.assertNotIn('vllm_ascend.quantization.methods.w8a8.w8a8_dynamic',sources)
