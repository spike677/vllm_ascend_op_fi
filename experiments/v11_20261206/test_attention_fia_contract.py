import copy
import unittest
import torch
from fault_injection.b3.attention_fia_contract import FIA, fresh_prefill


def tensor(name,shape,dtype='torch.bfloat16'):
    stride=[];size=1
    for n in reversed(shape):stride.insert(0,size);size*=n
    return dict(storage_id=name,shape=shape,stride=stride,offset=0,dtype=dtype,device='npu:0',version=None)


def fixture():
    q=tensor('q',[7,4,8]);k=tensor('k',[7,2,8]);v=tensor('v',[7,2,8]);mask=tensor('mask',[128,128],'torch.bool')
    geometry=dict(num_heads=4,num_kv_heads=2,head_size=8,scale=0.3535533905932738)
    begin=dict(kind='attention_begin',boundary='compute',site='layer',call=3,frame=1,sequence=1,
        metadata=dict(num_actual_tokens=7,actual_seq_lengths_q=[7],seq_lens_list=[7],causal=True),
        geometry=geometry,inputs=dict(query=[q],key=[k],value=[v]),mask=[mask])
    end=dict(kind='attention_end',boundary='compute',site='layer',call=3,frame=1,sequence=4)
    schema=torch._C.parse_schema(FIA)
    options={a.name:a.default_value for a in schema.arguments if 'Tensor' not in str(a.type)}
    options.update(actual_seq_lengths=[7],actual_seq_lengths_kv=[7],num_heads=4,num_key_value_heads=2,
        scale=geometry['scale'],input_layout='TND',sparse_mode=3,block_size=128)
    op=dict(kind='operator',schema=FIA,name='npu::npu_fused_infer_attention_score',overload='',frame=1,
        sequence=2,attention_boundary=3,actual_options=options,actual_options_complete=True,
        actual_option_sources={a.name:'provided' if a.name in ('query','key','value','atten_mask','actual_seq_lengths',
            'actual_seq_lengths_kv','num_heads','num_key_value_heads','scale','input_layout','sparse_mode','block_size')
            else 'omitted_schema_default' for a in schema.arguments},
        inputs=dict(query=[q],key=[k],value=[v],atten_mask=[mask]),outputs=[tensor('out',[7,4,8]),tensor('lse',[0])])
    return begin,end,op


class FIAContractTests(unittest.TestCase):
    def test_actual_kv_reader_envelope_uses_its_own_call_identity(self):
        b,e,o=fixture();b.update(kind='kv_backend_begin',boundary='reader');e.update(kind='kv_backend_end',boundary='reader')
        o['kv_boundary']=o.pop('attention_boundary')
        self.assertEqual(fresh_prefill(b,e,o,7)['valid_rows'],7)
        o['kv_boundary']=999
        with self.assertRaises(ValueError):fresh_prefill(b,e,o,7)

    def test_exact_live_roles_are_fragment_not_consumer_or_qualification(self):
        proof=fresh_prefill(*fixture(),7)
        self.assertEqual(proof['valid_rows'],7)
        self.assertFalse(proof['downstream_consumer_proven'])
        self.assertFalse(proof['qualification_granted'])

    def test_wrong_boundary_alias_padding_and_optional_cache_are_refused(self):
        for mutate in (
            lambda b,e,o:o.update(attention_boundary=9),
            lambda b,e,o:o.update(schema=FIA.replace('scale=1.', 'scale=2.')),
            lambda b,e,o:b['metadata'].update(num_actual_tokens=8),
            lambda b,e,o:o['inputs'].update(key=[tensor('foreign',[7,2,8])]),
            lambda b,e,o:o['inputs'].update(block_table=[tensor('pages',[1,8],'torch.int32')]),
            lambda b,e,o:o['actual_options'].update(actual_seq_lengths_kv=[8]),
            lambda b,e,o:o['actual_options'].update(next_tokens=0),
            lambda b,e,o:o['actual_option_sources'].pop('scale'),
            lambda b,e,o:o.update(outputs=[tensor('out',[8,4,8]),tensor('lse',[0])]),
        ):
            b,e,o=copy.deepcopy(fixture());mutate(b,e,o)
            with self.assertRaises(ValueError):fresh_prefill(b,e,o,7)


if __name__=='__main__':unittest.main()
