import sys,threading,time,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/overnight_20261203'))
from range_batch_control import concurrent_control,paired_deltas,controls_equal,fault_deltas
from review_range import batch_controls


def response(text):return {'choices':[{'text':text}]}
def rows():return [dict(index=0,response=response('a')),dict(index=1,response=response('b'))]


class BatchControls(unittest.TestCase):
    def test_refusal_has_no_fault_group_but_enabled_missing_group_is_error(self):
        self.assertEqual(fault_deltas([],rows(),lambda x:x,enabled=False),[])
        with self.assertRaises(ValueError):fault_deltas([],rows(),lambda x:x,enabled=True)
        with self.assertRaises(ValueError):fault_deltas(rows(),rows(),lambda x:x,enabled=False)
        doc=dict(status='STRUCTURED_ENABLE_REFUSAL',enable={'exit_code':4},scenario={'concurrency':2},baseline_batch=rows(),baseline_batch_repeat=rows(),off_batch=rows())
        self.assertEqual(batch_controls(doc),dict(baseline_exact=True,off_exact=True,effects=[]))
        with self.assertRaises(ValueError):batch_controls(dict(doc,fault=rows()))
        with self.assertRaises(ValueError):batch_controls(dict(doc,enable={'exit_code':0}))
    def test_two_control_requests_really_overlap_and_keep_ordinals(self):
        lock=threading.Lock();state={'active':0,'peak':0}
        def send(prompt,sampling):
            with lock:
                state['active']+=1;state['peak']=max(state['peak'],state['active'])
            time.sleep(.03)
            with lock:state['active']-=1
            return response(prompt)
        result=concurrent_control(send,'same',{'max_tokens':4},2)
        self.assertEqual(state['peak'],2)
        self.assertEqual([r['index'] for r in result],[0,1])
        self.assertEqual(state['active'],0)
    def test_completion_order_does_not_create_false_effect(self):
        self.assertEqual(paired_deltas(list(reversed(rows())),rows(),lambda x:x),[False,False])
        self.assertTrue(controls_equal(list(reversed(rows())),rows(),lambda x:x))
    def test_missing_duplicate_and_failed_responses_never_equal(self):
        for bad in ([rows()[0]], [rows()[0],rows()[0]]):
            with self.assertRaises(ValueError):paired_deltas(bad,rows(),lambda x:x)
        failed=[dict(index=0,error='timeout'),rows()[1]]
        self.assertEqual(paired_deltas(failed,rows(),lambda x:x),[None,False])
        self.assertFalse(controls_equal(failed,rows(),lambda x:x))
    def test_independent_review_uses_concurrent_controls_not_single_baseline(self):
        doc=dict(scenario={'concurrency':2},baseline=response('unrelated'),
                 baseline_batch=rows(),baseline_batch_repeat=list(reversed(rows())),
                 off_batch=rows(),fault=list(reversed(rows())))
        self.assertEqual(batch_controls(doc),dict(baseline_exact=True,off_exact=True,effects=[False,False]))
        doc['baseline_batch_repeat']=[dict(index=0,response=response('drift')),rows()[1]]
        self.assertFalse(batch_controls(doc)['baseline_exact'])
        del doc['off_batch']
        with self.assertRaisesRegex(ValueError,'GROUP_INCOMPLETE'):batch_controls(doc)


if __name__=='__main__':unittest.main()
