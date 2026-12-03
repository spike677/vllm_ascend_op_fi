import copy
import unittest
from dcatpfi_effect.questions import manifest
from dcatpfi_effect.comparison import exact_validation,historical_four_view
from tools.effect_raw_questions import manifest as legacy


class QuestionsComparison(unittest.TestCase):
    def record(self):
        workers=[]
        for rank in (0,1):
            refs={q['id']:dict(token_ids=[1,2,3,4],sha256=q['id'],prompt_token_ids=[rank+1])
                  for q in manifest()['questions']}
            phases=[]
            for phase in ('fault','fault_tf'):
                rows=[dict(logical_request=q['id'],position=p,prefix_sha256=f'{q["id"]}-{p}',sha256='a'*64,
                           statistics=dict(base_nll=1.,fault_nll=2.,same_prefix=True,kl_base_fault=.1,js=.02,
                                           relative_l2=.3,top1_equal=False,baseline_token_fault_rank=2,
                                           fault_nonfinite=dict(nan=0,posinf=0,neginf=0)))
                      for q in manifest()['questions'] for p in range(4)]
                phases.append(dict(phase=phase,teacher_forcing=phase=='fault_tf',logits=rows))
            workers.append(dict(rank=rank,references=refs,phases=phases))
        return dict(mechanism='18.api_half',owner='one',questions=manifest(),workers=workers)

    def test_validation_preserves_original_four_and_extension_is_separate(self):
        for suite, count, batch in (('validation4',4,False),('extension8',8,True)):
            row=manifest(suite)
            self.assertEqual(len(row['questions']),count)
            for k,v in legacy(batch=batch).items():self.assertEqual(row[k],v)
        self.assertNotEqual(manifest()['sha256'],manifest('extension8')['sha256'])
        with self.assertRaises(ValueError):manifest('guess')

    def test_kv_workload_retains_original_prefix_without_changing_base_suite(self):
        q=manifest(mechanism='external.row14_int8_token_post')
        prefix='Read these numbers: '+', '.join(str(x) for x in range(1,90))+'. '
        self.assertEqual([r['prompt'] for r in q['questions']],[prefix+r['prompt'] for r in manifest()['questions']])
        self.assertNotEqual(q['sha256'],manifest()['sha256'])

    def test_four_view_preserves_original_numeric_values_and_original_record(self):
        record=self.record();record['questions']=manifest('extension8')
        record['answers']=[dict(question_id=q['id'],logical_request=q['id']) for q in record['questions']['questions']]
        record['generation']=[dict(logical_request=q['id']) for q in record['questions']['questions']]
        for w in record['workers']:
            w['references'].update({q['id']:{'token_ids':[99]} for q in record['questions']['questions'][4:]})
        untouched=copy.deepcopy(record);view=historical_four_view(record)
        self.assertEqual(record,untouched)
        self.assertEqual(len(view['answers']),4)
        self.assertEqual(len(view['workers'][0]['references']),4)
        self.assertEqual(view['workers'][0]['phases'],record['workers'][0]['phases'])
        self.assertFalse(view['comparison_view']['numeric_statistics_modified'])
        record['questions']['questions'][0]['prompt']='drift'
        with self.assertRaisesRegex(ValueError,'WORKLOAD_UNREVIEWED'):historical_four_view(record)

    def test_owner_is_not_a_metric_but_any_numeric_change_fails_exact_match(self):
        old=self.record();new=copy.deepcopy(old);new['owner']='two'
        self.assertEqual(exact_validation(new,old)['status'],'EXACT_MATCH')
        new['workers'][0]['phases'][1]['logits'][1]['statistics']['fault_nll']+=1e-12
        self.assertEqual(exact_validation(new,old)['status'],'MISMATCH_REQUIRES_INVESTIGATION')

    def test_extension_reference_prefix_and_duplicates_are_not_comparable(self):
        old=self.record()
        for kind in ('extension','reference','prefix','duplicate'):
            new=copy.deepcopy(old)
            if kind=='extension':new['questions']=manifest('extension8')
            if kind=='reference':new['workers'][0]['references']['P1']['token_ids'][0]=9
            if kind=='prefix':new['workers'][0]['phases'][0]['logits'][0]['prefix_sha256']='different'
            if kind=='duplicate':new['workers'].append(copy.deepcopy(new['workers'][0]))
            with self.subTest(kind=kind),self.assertRaises(ValueError):exact_validation(new,old)
