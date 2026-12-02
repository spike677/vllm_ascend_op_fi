"""Synthetic review fixtures are not device evidence or qualification."""
import copy,json,tempfile,unittest
from pathlib import Path
from review_quant import review


class Review(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        audit=[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)]
        trace=[dict(rank=r,hidden=[[dict(finite=True,sha256='a'*64)] for _ in range(4)],logits=[[dict(finite=True,sha256='b'*64)] for _ in range(4)]) for r in (0,1)]
        self.data=dict(status='COMPLETE_PENDING_REVIEW',mechanisms=[])
        for mechanism,variant in [('external.quant_result_saturation','saturation'),('external.row37_rounding_trunc','rounding_trunc')]:
            item=dict(mechanism=mechanism,status='TWO_OWNERS_PENDING_REVIEW',missing_permit=dict(exit_code=4),negative_audit=audit,scopes=[])
            side={r:[] for r in (0,1)}
            for index in range(2):
                owner=mechanism+str(index);rid='request-'+owner
                counts=dict(observed=4,eligible=4,attempted=4,applied=4,changed=3,consumed=4,restored=4,failed=0)
                rows=[dict(rank=r,request_id=rid,completed=True,bytes_restored=True,observed_model_steps=4,coverage=counts) for r in (0,1)]
                scope=dict(owner=owner,members=[dict(rank=0,pid=1),dict(rank=1,pid=2)],audit=audit,
                    status=dict(requests=[dict(request_id=rid,ranks=rows)]),
                    disable=dict(recovery={k:True for k in ('bytes_restored','resources_zero','canary_exact','restored')}),
                    probability_changes=[dict(rank=r,positions=[dict(probability_values_changed=True) for _ in range(4)]) for r in (0,1)])
                for phase in ('normal','fault','off','health'):scope[phase]=dict(trace=copy.deepcopy(trace),seconds=1.)
                item['scopes'].append(scope)
                for rank in (0,1):
                    events=[]
                    for n in range(4):
                        e={k:True for k in ('eligible','applied','consumed','restored','same_stream_completed','original_execution_verified','output_forwarded_to_model')}
                        e.update(request_ids=[rid],failed=False,consumer_operator='npu::npu_quant_matmul',before_sha256='c'*64,restored_sha256='c'*64,changed=int(n<3),changed_elements=int(n<3),paired_output=dict(changed_elements=1),quantized_sha256='d'*64,effective_scale_sha256='e'*64)
                        events.append(e)
                    side[rank].append(dict(rank=rank,owner=owner,resources_zero=True,uncovered=[],sites=['linear'],forward_calls=[dict(linear=1) for _ in range(4)],events=events))
            self.data['mechanisms'].append(item)
            for rank,values in side.items():(self.root/('quant-'+variant+'-rank'+str(rank)+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in values))

    def run_review(self):
        (self.root/'report.json').write_text(json.dumps(self.data));return review(self.root)

    def test_valid_changed_below_applied_passes(self):self.assertEqual(self.run_review()['status'],'PASSED')
    def test_later_failure_does_not_promote_run_or_incomplete_mechanism(self):
        self.data['status']='FAILED'
        self.data['mechanisms'][1]['status']=None
        self.data['mechanisms'][1]['scopes']=self.data['mechanisms'][1]['scopes'][:1]
        result=self.run_review()
        self.assertEqual(result['status'],'NOT_PASSED')
        self.assertEqual(result['mechanism_results']['external.quant_result_saturation']['status'],'PASSED')
        self.assertEqual(result['mechanism_results']['external.row37_rounding_trunc']['status'],'NOT_PASSED')
        self.assertFalse(result['mechanism_results']['external.quant_result_saturation']['qualification_granted'])
    def test_counts_without_sidecar_do_not_prove_consumption(self):
        (self.root/'quant-saturation-rank1.jsonl').unlink()
        self.assertEqual(self.run_review()['status'],'NOT_PASSED')
    def test_distinct_cli_smoke_owner_is_not_a_third_acceptance_scope(self):
        item=self.data['mechanisms'][0]
        item['dcat_smoke']=dict(status='PASSED',mechanism=item['mechanism'],owner='cli-owner',audit=item['negative_audit'])
        for rank in (0,1):
            with (self.root/('quant-saturation-rank'+str(rank)+'.jsonl')).open('a') as f:
                f.write(json.dumps(dict(rank=rank,owner='cli-owner',resources_zero=True))+'\n')
        self.assertEqual(self.run_review()['status'],'PASSED')
        item['dcat_smoke']['owner']='other-owner'
        self.assertEqual(self.run_review()['status'],'NOT_PASSED')
    def test_false_recovery_and_other_owner_are_rejected(self):
        self.data['mechanisms'][0]['scopes'][1]['owner']='wrong-owner'
        self.data['mechanisms'][0]['scopes'][0]['off']['trace'][0]['hidden'][0][0]['sha256']='f'*64
        issues=self.run_review()['issues']
        self.assertTrue(any('SIDECAR_JOIN' in i for i in issues));self.assertTrue(any('FULL_RECOVERY' in i for i in issues))
    def test_missing_rank_and_failed_eligible_are_rejected(self):
        self.data['mechanisms'][0]['scopes'][0]['status']['requests'][0]['ranks'][0]['coverage']['failed']=1
        self.data['mechanisms'][1]['negative_audit']=[]
        self.assertEqual(self.run_review()['status'],'NOT_PASSED')


if __name__=='__main__':unittest.main()
