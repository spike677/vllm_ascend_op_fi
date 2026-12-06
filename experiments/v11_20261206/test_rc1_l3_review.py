import copy,json,tempfile,unittest
from pathlib import Path
from rc1_l3_review import equivalent_requests,request_proof,rows,event_requests

class OriginalReviewTests(unittest.TestCase):
    def test_request_parameters_cannot_change_between_stages(self):
        original=dict(prompt='actual',max_tokens=4,seed=42,temperature=0,request_id='baseline')
        self.assertTrue(equivalent_requests(original,dict(original,request_id='restored')))
        for change in ({'prompt':'different'},{'max_tokens':8},{'temperature':1}):
            self.assertFalse(equivalent_requests(original,dict(original,**change)))

    def test_missing_duplicate_rank_or_unjoined_hash_is_rejected(self):
        document=dict(exit_code=0,ranks=[dict(rank=r,ok=True,value={}) for r in (0,1)])
        self.assertEqual(set(rows(document,[0,1])),{0,1})
        for rr in (document['ranks'][:1],[document['ranks'][0]]*2):
            with self.assertRaises(ValueError):rows(dict(document,ranks=rr),[0,1])
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            request=dict(request_id='test',max_tokens=4)
            reply=dict(choices=[dict(token_ids=[1,2,3,4],finish_reason='length')],usage=dict(completion_tokens=4))
            (root/'x.json').write_text(json.dumps(dict(request=request,response=reply,seconds=1)))
            step=dict(request_row_join=True,logits_sha256='a'*64,nan=0,posinf=0,neginf=0)
            evidence=dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=dict(requests={'cmpl-test-0':[dict(step) for _ in range(4)]})) for r in (0,1)])
            def save(value):(root/'x-evidence.json').write_text(json.dumps(dict(response=value)))
            save(evidence);self.assertFalse(request_proof(root,'x',[0,1])['nonfinite'])
            for key,value in [('request_row_join',False),('logits_sha256','b'*64),('nan',1)]:
                broken=copy.deepcopy(evidence);broken['ranks'][1]['value']['requests']['cmpl-test-0'][0][key]=value;save(broken)
                with self.assertRaises(ValueError):request_proof(root,'x',[0,1])

    def test_control_event_requires_actual_weight_request_readers(self):
        event=dict(request_ids=['@control/enable'],frame=0,counts=dict(eligible=1),reader_calls=2,readers=['qmm'],request_reads=[dict(frame=i+1,request_ids=[rid],reader='qmm') for i,rid in enumerate(('q1','q2'))])
        event_requests(event,{'q1','q2'},'weight')
        for kind,ids in [('weight',{'q1'}),('transient',{'q1','q2'})]:
            with self.assertRaises(ValueError):event_requests(event,ids,kind)

if __name__=='__main__':unittest.main()
