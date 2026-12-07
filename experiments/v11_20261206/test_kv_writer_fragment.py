import copy
import unittest
from test_attention_fia_contract import tensor
from test_kv_slot_contract import notice
from fault_injection.b3.kv_slot_contract import slot_map
from fault_injection.b3.kv_writer_fragment import SCATTER,CLONE,writer_fragment


def fixture():
    key=tensor('key',[3,16]);value=tensor('value',[3,16]);slots=tensor('slots',[3],'torch.int32')
    caches=[[tensor('kcache',[12,4,2,8])],[tensor('vcache',[12,4,2,8])]]
    b=dict(kind='kv_backend_begin',boundary='writer',site='layer.3',frame=1,call=9,sequence=0,
        inputs={'key':[key],'value':[value]},slot_source_tensor=[slots],slot_tensor=[slots],slot_values=[39,16,17],block_table_values=[[9,4]],
        sequence_lengths=[6],notice=notice(),caches=caches,expected_writer_sha256=['a'*64,'b'*64])
    b['mapping']=slot_map(b['notice'],b['site'],caches[0][0]['shape'],b['slot_values'],[9,4],6)
    clone=dict(kind='operator',sequence=1,frame=1,schema=CLONE,inputs={'self':[key]},outputs=[tensor('key-copy',[3,16])])
    op=dict(kind='operator',sequence=2,frame=1,schema=SCATTER,name='npu::npu_scatter_pa_kv_cache',overload='',kv_boundary=9,
        actual_options_complete=True,actual_options={'cache_mode':'Norm'},inputs=dict(key=clone['outputs'],value=[value],key_cache=caches[0],value_cache=caches[1],slot_mapping=[slots]),outputs=[])
    e=dict(kind='kv_backend_end',boundary='writer',site='layer.3',frame=1,call=9,sequence=3,written_sha256=['a'*64,'b'*64])
    return [b,clone,op,e],b,e


class KVWriterFragmentTests(unittest.TestCase):
    def test_slot_parent_version_requires_explicit_nonmutating_alias(self):
        es,b,e=fixture();parent=copy.deepcopy(b['slot_tensor'][0]);parent['version']=109
        b['slot_source_tensor']=[parent]
        alias=dict(kind='operator',sequence=2,frame=1,
            schema='aten::slice.Tensor(Tensor(a) self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1) -> Tensor(a)',
            inputs={'self':[copy.deepcopy(parent)]},outputs=copy.deepcopy(b['slot_tensor']))
        es.insert(2,alias);es[3]['sequence']=3;e['sequence']=4
        self.assertEqual(writer_fragment(es,b,e)['source_chains']['slots'],[2])
        for change in (lambda x:x.update(schema=CLONE.replace('clone','zero_')),
                       lambda x:x['inputs']['self'][0].update(version=110),
                       lambda x:x['outputs'][0].update(offset=1)):
            trial=copy.deepcopy((es,b,e));change(trial[0][2])
            with self.assertRaises(ValueError):writer_fragment(*trial)

    def test_real_contiguous_copy_and_written_bytes_only_prove_writer(self):
        proof=writer_fragment(*fixture());self.assertEqual(proof['source_chains']['key'],[1])
        for key in ('reader_proven','head_ownership_proven','engine_ticket_proven','binding_granted'):self.assertFalse(proof[key])

    def test_foreign_slot_cache_operand_format_or_postwrite_bytes_refuse(self):
        for change in (
            lambda es,b,e:es[2]['inputs'].update(slot_mapping=[tensor('foreign',[3],'torch.int32')]),
            lambda es,b,e:es[2]['inputs'].update(key_cache=[tensor('other',[12,4,2,8])]),
            lambda es,b,e:es[2]['actual_options'].update(cache_mode='PA_NZ'),
            lambda es,b,e:es[1].update(schema=CLONE.replace('clone','zero_')),
            lambda es,b,e:e.update(written_sha256=['c'*64,'b'*64]),
            lambda es,b,e:b.update(slot_values=[39,40,41]),
            lambda es,b,e:es[2]['inputs'].update(seq_lens=[tensor('extra',[1],'torch.int32')]),
        ):
            args=copy.deepcopy(fixture());change(*args)
            with self.assertRaises(ValueError):writer_fragment(*args)


if __name__=='__main__':unittest.main()
