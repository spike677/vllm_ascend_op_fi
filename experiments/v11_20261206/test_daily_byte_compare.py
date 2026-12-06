import copy,json,pathlib,tempfile,unittest
from daily_byte_compare import compare_summaries,compare_items


class DailyByteCompareTests(unittest.TestCase):
    def row(self):
        return dict(hashes=[dict(rank=r,steps=['a'*64,'b'*64]) for r in (0,1)],choices=[dict(index=0,text='answer')],nonfinite=False)

    def test_rank_order_does_not_hide_missing_rank_or_changed_position(self):
        a=self.row();b=copy.deepcopy(a);b['hashes'].reverse()
        self.assertTrue(compare_summaries([a],[b],[0,1])[0]['full_logits_bitwise_equal'])
        b['hashes'][0]['steps'][1]='c'*64
        self.assertFalse(compare_summaries([a],[b],[0,1])[0]['full_logits_bitwise_equal'])
        b['hashes'][0]['rank']=0
        with self.assertRaisesRegex(ValueError,'RANK_SET'):compare_summaries([a],[b],[0,1])

    def test_missing_or_reordered_batch_choice_rejected(self):
        a=self.row();b=copy.deepcopy(a);a['choice_index']=0;b['choice_index']=1
        with self.assertRaisesRegex(ValueError,'BATCH_CHOICE_ORDER'):compare_summaries([a],[b],[0,1])
        with self.assertRaisesRegex(ValueError,'CASE_SET'):compare_summaries([a],[],[0,1])

    def test_exact_inputs_and_identity_required_even_if_logits_match(self):
        with tempfile.TemporaryDirectory() as d:
            roots=[pathlib.Path(d)/n for n in ('old','new')]
            for root,sha in zip(roots,('a'*64,'b'*64)):
                root.mkdir();(root/'review.json').write_text(json.dumps(dict(status='PASSED',mode='daily',source_manifest_sha256=sha)))
                for name in ('baseline','fault','restored'):
                    p=root/name;p.mkdir();(p/'summary.json').write_text(json.dumps([self.row() for _ in range(16)]))
                    for question in range(8):
                        for tokens in (4,8):
                            (p/(str(question)+'-'+str(tokens)+'.request.json')).write_text(json.dumps(dict(prompt='exact'+str(question),max_tokens=tokens,seed=42,request_id=str(root))))
            report=compare_items(*roots,left_sha='a'*64,right_sha='b'*64)
            self.assertEqual(report['status'],'BITWISE_EQUAL');self.assertFalse(report['qualification_migrated'])
            with self.assertRaisesRegex(ValueError,'IDENTITY'):compare_items(*roots,left_sha='x'*64,right_sha='b'*64)
            (roots[1]/'fault/0-4.request.json').write_text(json.dumps(dict(prompt='different',max_tokens=4,seed=42)))
            with self.assertRaisesRegex(ValueError,'INPUT_DRIFT'):compare_items(*roots,left_sha='a'*64,right_sha='b'*64)


if __name__=='__main__':unittest.main()
