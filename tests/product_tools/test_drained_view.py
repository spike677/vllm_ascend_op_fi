from types import SimpleNamespace
from unittest import TestCase
from dcatpfi_tools.b3_cli import render


class DrainedView(TestCase):
    def setUp(self):
        self.proof=dict(stage='no_write',action='enable',state_unchanged=True,resume_allowed=True)
        self.result=dict(exit_code=4,code='SERVICE_DRAINED_REFUSED',recovery_proven=True,
                         evidence=dict(no_write=dict(proof=self.proof)))
        self.args=SimpleNamespace(verb='inject',name='sampling.noise_bias')

    def test_no_write_not_rollback(self):
        self.assertEqual(render(self.args,self.result)[-1],'未改动状态，服务可继续')
        self.result.update(code='SERVICE_APPLIED_REFUSED')
        self.assertEqual(render(self.args,self.result)[-1],'已恢复，可以继续服务')

    def test_no_resume_without_proof(self):
        for key in self.proof:
            self.proof[key], saved = None,self.proof[key]
            self.assertNotIn('可继续',render(self.args,self.result)[-1])
            self.proof[key]=saved
        self.result.update(recovery_required=True)
        self.assertIn('隔离',render(self.args,self.result)[-1])
        self.result.update(recovery_required=False,service_healthy=False)
        self.assertNotIn('可继续',render(self.args,self.result)[-1])
