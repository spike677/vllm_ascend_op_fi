import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from tools.service_validation import q4_dispatch_review as branch
from tools.service_validation import q4_schedule_review as workload


class ColumnSchedules(unittest.TestCase):
    def test_require_reviewed_source(self):
        with TemporaryDirectory() as temp:
            (Path(temp)/'ascend_forward_context.py').write_bytes(b"raise RuntimeError('do not execute')")
            with self.assertRaisesRegex(ValueError,'UNREVIEWED_SOURCE'):
                branch.communication(Path(temp),'A2')

    def test_real_code_and_scale_must_change_at_the_same_slot(self):
        out=workload.scenarios()
        self.assertFalse(out['qualification_granted'])
        cases=out['cases']
        self.assertEqual([cases[k]['joint'] for k in ('1+1','8+0','4+4','7+1')],[0,56,48,48])
        self.assertEqual(cases['7+1']['routes'],64)
        self.assertEqual(cases['7+1']['members_after_tp_dedup'],8)
        self.assertEqual(cases['0+2']['remote_routes'],8)
        self.assertEqual(cases['different_expert_destinations']['joint'],8)
        self.assertEqual(cases['one_choice_many_tokens']['joint'],0)
        self.assertEqual(cases['full_capacity']['members_after_tp_dedup'],64)
        self.assertEqual(sum(cases['split_wave_'+i]['joint'] for i in ('1','2')),0)
        self.assertGreater(cases['cold_uncached_rows']['ignored_source_rows'],0)

    def test_refuse_stale_roster_and_mixed_sources(self):
        for reason,change in (
                ('COLUMN_TP_DRIFT',lambda rs:rs[1]['frame']['requests'].reverse()),
                ('COLUMN_MEMBERS',lambda rs:rs.pop()),
                ('COLUMN_SLOT',lambda rs:rs[0]['frame']['slots'].__setitem__(0,32)),
                ('DUPLICATE_REQUEST',lambda rs:rs[2]['frame']['requests'].__setitem__(
                      0,rs[0]['frame']['requests'][0])),
                ('COLUMN_TRANSFER',lambda rs:rs[2].update(column_binding='stale'))):
            with self.subTest(reason=reason):
                group,columns,records=workload.sources(((1,1),(1,)))
                change(records)
                with self.assertRaisesRegex(ValueError,reason):
                    columns.sources(records,group.members)
