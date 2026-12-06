import copy,unittest
from rc1_continuation import resume_plan

class ContinuationTests(unittest.TestCase):
    def test_only_reviewed_unaffected_items_continue_after_proven_cleanup(self):
        plan=dict(items=[{'name':n} for n in ('done','failed','next')],members=[0,1],source_manifest_sha256='s',tool_manifest={'tool':'h'})
        cp=dict(items={'done':{'status':'COMPLETE'},'failed':{'status':'PAUSED'}});failure=dict(item='failed')
        decision=dict(decision='continue_unaffected',scope='item',failed_item='failed',blocked_names=['failed'],failure_sha256='x',reason='reviewed item failure')
        audit=dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=dict(owner=None,recovery_required=False,**{k:0 for k in ('active_hooks','method_pins','snapshots','pending','kv_leases','native_regions','hccl_state','hccl_buffer_bytes')})) for r in (0,1)])
        result=resume_plan(plan,cp,failure,decision,'x',audit)
        self.assertEqual(result['items'],[{'name':'next'}]);self.assertEqual(result['tool_manifest'],plan['tool_manifest'])
        for change in ({'failure_sha256':'stale'},{'blocked_names':['failed','done']},{'blocked_names':['unknown']},{'reason':''},{'scope':'shared_runtime'}):
            with self.assertRaises(ValueError):resume_plan(plan,cp,failure,dict(decision,**change),'x',audit)
        bad=copy.deepcopy(audit);bad['ranks'][1]['value']['recovery_required']=True
        with self.assertRaises(ValueError):resume_plan(plan,cp,failure,decision,'x',bad)

if __name__=='__main__':unittest.main()
