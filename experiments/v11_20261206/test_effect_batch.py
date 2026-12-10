import copy
import tempfile
import unittest
from pathlib import Path
from dcatpfi_tools.b3_effect_batch import joined_requests,batch_frames,stage


class BatchEffectTests(unittest.TestCase):
    def evidence(self):
        return [dict(rank=r,ok=True,value=dict(requests={f'cmpl-test-{i}-abcdef12':[
            dict(request_row_join=True,logits_sha256='a'*64)] for i in range(8)})) for r in (0,1)]

    def test_join_uses_choice_index_not_json_or_rank_order(self):
        body=dict(choices=[dict(index=i,text=str(i)) for i in reversed(range(8))])
        rows=self.evidence();rows.reverse()
        ids=joined_requests(body,rows,[0,1],'cmpl-test')
        self.assertEqual(ids[3],'cmpl-test-3-abcdef12')
        rows[0]['value']['requests'].pop(ids[3])
        with self.assertRaisesRegex(ValueError,'RANK_REQUEST_JOIN'):joined_requests(body,rows,[0,1],'cmpl-test')

    def frames(self):
        return [dict(rank=r,ok=True,value=dict(complete=True,dropped=0,frames=[dict(rank=r,sequence=3,
            scheduled={str(i):1 for i in range(8)},target_count_delta=[[2,2,0],[1,1,0]],failure=None)])) for r in (0,1)]

    def test_actual_b8_and_consumption_are_required_on_both_ranks(self):
        rows=self.frames();ids=list(map(str,range(8)))
        self.assertEqual(batch_frames(rows,[0,1],ids)['status'],'ACTUAL_B8_CONSUMED')
        for mutation,reason in (
            (lambda x:x['value']['frames'][0]['scheduled'].pop('7'),'ACTUAL_B8'),
            (lambda x:x['value']['frames'][0]['target_count_delta'].__setitem__(0,[2,1,0]),'CONSUMPTION'),
            (lambda x:x['value'].__setitem__('dropped',1),'INCOMPLETE'),
            (lambda x:x['value']['frames'][0].__setitem__('sequence',4),'SCHEDULE')):
            bad=copy.deepcopy(rows);mutation(bad[1])
            with self.assertRaisesRegex(ValueError,reason):batch_frames(bad,[0,1],ids)

    def test_score_each_real_request_keeps_four_question_replicas(self):
        import dcatpfi_tools.b3_effect_batch as module
        from unittest.mock import patch
        refs=[dict(question=i%4+1,replica=i//4,choice_index=i,prompt=[100+i],tokens=[20,21][:1+i%2]) for i in range(8)]
        with tempfile.TemporaryDirectory() as directory:
            class Fake:
                root=Path(directory)
                def control(self,action,payload):
                    assert action=='score'
                    assert payload['request_id'].startswith('actual-')
                    return dict(ranks=[dict(rank=r,ok=True,value=dict(logits_sha256='a'*64,logprob=-1,status='FINITE')) for r in (0,1)])
            calls=[]
            def request(measure,prompts,tokens,label,active):
                calls.append((len(prompts),active))
                return dict(choices=[dict(index=i,prompt_token_ids=p) for i,p in enumerate(prompts)]),{i:'actual-'+str(i) for i in range(8)},[0,1]
            with patch.object(module,'request',request):values=stage(Fake(),'fault',refs)
            self.assertEqual(calls,[(8,True),(8,True)])
            self.assertEqual(len(values),12)
            self.assertEqual({(r['question'],r['replica']) for r in values},{(q,r) for q in range(1,5) for r in (0,1)})


if __name__=='__main__':unittest.main()
