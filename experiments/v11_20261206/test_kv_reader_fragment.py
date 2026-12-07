import copy
import unittest
from test_attention_fia_contract import tensor,fixture as fia_fixture
from fault_injection.b3.kv_reader_fragment import reader_fragment
from fault_injection.b3.attention_output_path import COPY


def fixture():
    b,e,op=fia_fixture();b.update(boundary='reader',sequence=0,
        mapping=dict(token_count=1,token_start=7),sequence_lengths=[8],
        caches=[[tensor('kc',[9,128,2,8])],[tensor('vc',[9,128,2,8])]],
        block_table_tensor=[tensor('table',[1,72],'torch.int32')])
    b['inputs']['query']=[tensor('q',[1,4,8])]
    op.update(sequence=1,kv_boundary=b['call'])
    op['actual_options'].update(actual_seq_lengths=[1],actual_seq_lengths_kv=[8])
    op['inputs'].update(query=b['inputs']['query'],key=[tensor('kc',[9,128,16])],value=[tensor('vc',[9,128,16])],block_table=b['block_table_tensor'])
    op['outputs'][0]=tensor('out',[1,4,8]);b['inputs']['output']=[tensor('target',[1,4,8])]
    copy_op=dict(kind='operator',sequence=2,frame=b['frame'],schema=COPY,
        inputs=dict(self=b['inputs']['output'],src=[op['outputs'][0]]),outputs=b['inputs']['output'])
    e.update(sequence=3,boundary='reader',outputs=b['inputs']['output'])
    return [b,op,copy_op,e],b,e


class KVReaderFragmentTests(unittest.TestCase):
    def test_real_cache_reads_do_not_prove_ownership_or_restore(self):
        proof=reader_fragment(*fixture());self.assertTrue(proof['actual_cache_reader'])
        for key in ('restoration_proven','head_ownership_proven','binding_granted'):self.assertFalse(proof[key])

    def test_foreign_cache_table_changed_layout_and_options_refuse(self):
        for change in (
            lambda es,b,e:es[1]['inputs'].update(key=[tensor('foreign',[9,128,16])]),
            lambda es,b,e:es[1]['inputs'].update(block_table=[tensor('other',[1,72],'torch.int32')]),
            lambda es,b,e:es[1]['actual_options'].update(actual_seq_lengths_kv=[9]),
            lambda es,b,e:es[1].update(kv_boundary=999),
            lambda es,b,e:es[1]['inputs'].update(key_antiquant_scale=[tensor('scale',[1])]),
            lambda es,b,e:b['mapping'].update(token_start=0),
            lambda es,b,e:es[2]['inputs'].update(src=[tensor('foreign',[1,4,8])]),
            lambda es,b,e:e.update(outputs=[tensor('foreign',[1,4,8])]),
        ):
            args=copy.deepcopy(fixture());change(*args)
            with self.assertRaises(ValueError):reader_fragment(*args)


if __name__=='__main__':unittest.main()
