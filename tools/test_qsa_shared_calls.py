import copy
import unittest
from review_qsa_shared_calls import correlate


def fixture():
    events=[]
    def add(**v):
        v.update(sequence=len(events),rank=0,frame=1,call_id=len(events)+1)
        events.append(v);return v
    def tensor(storage,dtype):
        return dict(storage_id=storage,shape=[2,2],stride=[2,1],offset=0,dtype=dtype,device='npu:0',version=None)
    for layer in (3,7):
        pair=[tensor(str(layer)+'q','torch.int8'),tensor(str(layer)+'s','torch.float32')]
        add(kind='operator',name='npu::npu_dynamic_quant',outputs=pair)
        for suffix in ('qkv_proj','indexer.index_qk_proj'):
            site=f'model.layers.{layer}.self_attn.{suffix}'
            parent=add(kind='api_begin',site=site+'.quant_method.apply',inputs=[{'module_site':site}])
            add(kind='operator',name='npu::npu_quant_matmul',inputs={'x1':[pair[0]],'pertoken_scale':[pair[1]]},parent_api_call=parent['call_id'])
    return events


class SharedCallsTest(unittest.TestCase):
    def test_actual_pair_correspondence(self):
        r=correlate(fixture(),0)
        self.assertEqual((r['production_calls'],r['consumer_calls']),(2,4))
        self.assertFalse(r['injected_consumption_proven'])

    def test_same_count_ratio_does_not_prove_pairing(self):
        events=fixture();first=events[0]['outputs']
        for e in events[6:]:
            if e.get('name')=='npu::npu_quant_matmul':e['inputs']={'x1':[first[0]],'pertoken_scale':[first[1]]}
        with self.assertRaisesRegex(AssertionError,'TWO_DISTINCT_READERS'):correlate(events,0)

    def test_scale_mismatch_is_not_same_production(self):
        events=copy.deepcopy(fixture());events[2]['inputs']['pertoken_scale'][0]=dict(events[2]['inputs']['pertoken_scale'][0],storage_id='other')
        with self.assertRaisesRegex(AssertionError,'UNMATCHED'):correlate(events,0)

    def test_wrapper_label_without_actual_layer_is_rejected(self):
        events=fixture();events[1]['inputs']=[{'module_site':'other'}]
        with self.assertRaisesRegex(AssertionError,'LAYER_ARGUMENT'):correlate(events,0)


if __name__=='__main__':unittest.main()
