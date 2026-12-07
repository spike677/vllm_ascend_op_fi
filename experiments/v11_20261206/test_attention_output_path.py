import copy
import unittest
from test_attention_fia_contract import fixture,tensor
from fault_injection.b3.attention_output_path import full_copy,COPY


def capture():
    begin,end,fia=fixture();dst=tensor('destination',[7,4,8])
    begin['inputs']['output']=[dst];end['outputs']=[dst]
    op=dict(kind='operator',sequence=3,frame=1,schema=COPY,inputs=dict(self=[dst],src=[fia['outputs'][0]]),outputs=[dst])
    return [dict(kind='frame_begin'),begin,fia,op,end],begin,end,fia


class AttentionOutputPathTests(unittest.TestCase):
    def test_real_copy_proves_transfer_but_not_numeric_consumer(self):
        proof=full_copy(*capture())
        self.assertEqual(proof['copy_sequence'],3)
        self.assertFalse(proof['downstream_consumer_proven'])
        self.assertFalse(proof['binding_granted'])

    def test_missing_partial_foreign_broadcast_and_unreviewed_copy_refused(self):
        for mutate in (
            lambda es,b,e,f:es[3].update(kind='metadata'),
            lambda es,b,e,f:es[3]['inputs'].update(src=[tensor('out',[1,4,8])]),
            lambda es,b,e,f:es[3]['inputs'].update(self=[tensor('other',[7,4,8])]),
            lambda es,b,e,f:es[3]['inputs'].update(self=[tensor('destination',[7,32])]),
            lambda es,b,e,f:es[3].update(schema=COPY.replace('copy_','other_copy')),
            lambda es,b,e,f:e.update(outputs=[tensor('other',[7,4,8])]),
        ):
            args=copy.deepcopy(capture());mutate(*args)
            with self.assertRaises(ValueError):full_copy(*args)

    def test_later_destination_overwrite_is_not_hidden(self):
        events,begin,end,fia=capture()
        end['sequence']=5
        events.insert(4,dict(kind='operator',sequence=4,frame=1,schema='aten::zero_(Tensor(a!) self) -> Tensor(a!)',
            inputs={'self':begin['inputs']['output']},outputs=begin['inputs']['output']))
        with self.assertRaisesRegex(ValueError,'AFTER_COPY_UNREVIEWED'):full_copy(events,begin,end,fia)


if __name__=='__main__':unittest.main()
