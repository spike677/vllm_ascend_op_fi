import copy
import unittest
from test_attention_fia_contract import tensor
from fault_injection.b3.attention_alias_fragment import natural_base,EMPTY,VIEW


def case():
    base=tensor('allocation',[7,32]);view=tensor('allocation',[7,4,8])
    allocation=dict(kind='operator',frame=1,sequence=0,schema=EMPTY,inputs={},outputs=[base])
    alias=dict(kind='operator',frame=1,sequence=1,schema=VIEW,inputs={'self':[base]},outputs=[view])
    writer=dict(kind='attention_begin',boundary='writer',frame=1,sequence=2,site='layer',inputs={'output':[view]})
    returned=dict(kind='module_output',frame=1,sequence=3,site='layer',outputs=[base])
    return [allocation,alias,writer,returned],writer,returned


class NaturalBaseTests(unittest.TestCase):
    def test_allocation_view_return_is_only_baseline_fragment(self):
        proof=natural_base(*case())
        self.assertTrue(proof['natural_base_view'])
        self.assertFalse(proof['binding_granted'])
        self.assertFalse(proof['base_unchanged_during_fault_proven'])

    def test_missing_natural_base_private_return_partial_or_early_write_refused(self):
        for change in (
            lambda es,w,r:es[0].update(schema=EMPTY.replace('empty','zeros')),
            lambda es,w,r:es[1].update(schema=VIEW.replace('view','clone')),
            lambda es,w,r:r.update(outputs=[tensor('private',[7,32])]),
            lambda es,w,r:w.update(site='other'),
        ):
            args=copy.deepcopy(case());change(*args)
            with self.assertRaises(ValueError):natural_base(*args)

    def test_pre_writer_zeroing_is_not_natural_untouched_base(self):
        events,w,r=case();w['sequence']=3;r['sequence']=4
        events.insert(2,dict(kind='operator',frame=1,sequence=2,schema='aten::zero_(Tensor(a!) self) -> Tensor(a!)',
            inputs={'self':events[0]['outputs']},outputs=events[0]['outputs']))
        with self.assertRaisesRegex(ValueError,'TOUCHED_BEFORE_WRITER'):natural_base(events,w,r)


if __name__=='__main__':unittest.main()
