"""Pending C-class regression: proven pre-write callback errors must release owned pause."""
import unittest
from dcatpfi_tools.scheduler_control import SchedulerControl

class Engine:
    def __init__(self):self.paused=False;self.resumed=0
    def get(self,path):return {'is_paused':self.paused}
    def post(self,path,payload):
        if path.startswith('/pause?'):
            self.paused=True;return {'status':'paused'}
        if path=='/resume':
            self.paused=False;self.resumed+=1;return {'status':'resumed'}
        raise AssertionError(path)

class ExceptionResumeTests(unittest.TestCase):
    def check_refusal(self,error,expected_code):
        engine=Engine();control=SchedulerControl(engine)
        def before_write():raise error
        result=control.dispatch('enable',before_write,safe_refusal=lambda:True)
        self.assertEqual(result['exit_code'],expected_code)
        self.assertFalse(engine.paused,'owned pause retained after proven pre-write failure')
        self.assertEqual(engine.resumed,1)
    def test_structured_two_rank_refusal(self):
        self.check_refusal(ValueError('DEPLOYMENT_CONTROL_REFUSED: rank0/1 pre-write'),4)
    def test_callback_timeout_with_no_write_proof(self):
        self.check_refusal(TimeoutError('select timed out; all-rank no-write proof available'),5)
    def test_one_rank_refusal_with_group_no_write_proof(self):
        self.check_refusal(ValueError('DEPLOYMENT_CONTROL_REFUSED: rank1 pre-write, rank0 idle'),4)

if __name__=='__main__':unittest.main()
