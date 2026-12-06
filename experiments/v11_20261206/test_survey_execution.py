import copy,types,unittest
from v11_survey_server import validate,EXTENSION
from survey_result_review import review,digest


class SurveyExecutionTests(unittest.TestCase):
    def response(self):
        names=['n'+str(i) for i in range(67)];rows=[]
        for rank in (0,1):
            row=dict(rank=rank,members=[0,1],readonly_verified=True,permit_installed=False,fault_binding_installed=False,qualified=False,
                     recipes={n:dict(catalogue=dict(supported=True)) for n in names},
                     c22_target_comparison=dict(status='MATCHED',internal_recipes=67,recipes={n:dict(matched=True,same_live_objects=True) for n in names}))
            row['sha256']=digest(row);rows.append(row)
        return dict(status='READONLY_COMPLETE',qualified=False,ranks=rows),names

    def test_readonly_host_and_extension_are_fixed(self):
        args=types.SimpleNamespace(host='127.0.0.1',worker_extension_cls=EXTENSION,tensor_parallel_size=2,enable_expert_parallel=False)
        validate(args)
        for key,value in (('host','0.0.0.0'),('worker_extension_cls','B3Extension'),('tensor_parallel_size',4),('enable_expert_parallel',True)):
            changed=copy.copy(args);setattr(changed,key,value)
            with self.assertRaises(ValueError):validate(changed)

    def test_missing_rank_and_tampered_digest_are_rejected(self):
        response,names=self.response();self.assertEqual(review(response,expected_recipes=names)['status'],'READONLY_REVIEWED')
        response['ranks'].pop()
        with self.assertRaisesRegex(ValueError,'RANK_SET'):review(response,expected_recipes=names)
        response,names=self.response();response['ranks'][0]['qualified']=True
        with self.assertRaisesRegex(ValueError,'DOCUMENT_SHA'):review(response,expected_recipes=names)

    def test_equal_target_count_is_insufficient(self):
        response,names=self.response();row=response['ranks'][0];row['c22_target_comparison']['recipes'][names[0]]['same_live_objects']=False
        row.pop('sha256');row['sha256']=digest(row)
        with self.assertRaisesRegex(ValueError,'LIVE_OBJECT'):review(response,expected_recipes=names)
        # V2 is a new model, so its differences are retained, not called Qwen-equivalent.
        row['c22_target_comparison']['status']='MISMATCH';row.pop('sha256');row['sha256']=digest(row)
        result=review(response,expected_recipes=names,require_c22_equivalent=False)
        self.assertFalse(result['ranks'][0]['c22_equal']);self.assertFalse(result['qualification_granted'])
