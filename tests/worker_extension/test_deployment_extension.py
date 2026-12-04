import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

P='demoncat.runtime.vllm_ascend.worker_extension'


class DeploymentExtension(unittest.TestCase):
    def test_stable_import_without_optional_measurement_or_experiment_imports(self):
        module=importlib.import_module(P)
        cls=module.DemonCATWorkerExtension
        self.assertEqual(cls.__module__,P+'.deployment_extension')
        self.assertTrue(callable(cls.demoncat_persistent_census))
        self.assertTrue(callable(cls.demoncat_kv_page_evidence))
        self.assertFalse(hasattr(cls,'forced_model_failure'))
        self.assertFalse(hasattr(cls,'suite_control'))
        self.assertFalse(hasattr(cls,'initialize_deployment'))

    def test_rpc_cannot_create_authority(self):
        from demoncat.runtime.vllm_ascend.worker_extension import DemonCATWorkerExtension
        worker=DemonCATWorkerExtension()
        result=worker.demoncat_deployment_control('initialize',{},'arbitrary')
        self.assertEqual(result['status'],'REFUSED')
        self.assertIn('TRUSTED_BOOTSTRAP_REQUIRED',result['reason'])
        self.assertFalse(hasattr(worker,'_demoncat_deployment_acceptance_authority'))

    def test_local_load_hook_runs_after_real_load_once(self):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_startup import install_load_hook
        events=[]
        class Worker:
            def load_model(self):events.append('load');return 42
            def demoncat_deployment_control(self):pass
        install_load_hook(Worker,lambda w:events.append('local-init'))
        install_load_hook(Worker,lambda w:events.append('wrong-init'))
        self.assertEqual(Worker().load_model(),42)
        self.assertEqual(events,['load','local-init'])

    def test_failed_model_load_never_initializes(self):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_startup import install_load_hook
        calls=[]
        class Worker:
            def load_model(self):raise RuntimeError('MODEL_LOAD_FAILED')
        install_load_hook(Worker,lambda w:calls.append(w))
        with self.assertRaisesRegex(RuntimeError,'MODEL_LOAD_FAILED'):Worker().load_model()
        self.assertEqual(calls,[])

    def test_capture_overflow_preserves_forward_and_restores_before_refusal(self):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_capture import control
        class Runner:
            def execute_model(self,scheduler):return 'computed'
        runner=Runner();worker=SimpleNamespace(model_runner=runner)
        with patch(P+'.qwen38.bootstrap.idle',return_value={}):control(worker,'capture_start',{})
        scheduler=SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id=str(i),prompt_token_ids=[1,2]) for i in range(9)])
        self.assertEqual(runner.execute_model(scheduler),'computed')
        with self.assertRaisesRegex(ValueError,'REQUEST_BUDGET'):control(worker,'capture_stop',{})
        self.assertNotIn('execute_model',vars(runner))
        self.assertFalse(hasattr(worker,'_dcat_startup_capture'))

    def test_capture_does_not_remove_another_wrapper(self):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_capture import control
        class Runner:
            def execute_model(self,scheduler):return 'computed'
        runner=Runner();worker=SimpleNamespace(model_runner=runner)
        with patch(P+'.qwen38.bootstrap.idle',return_value={}):control(worker,'capture_start',{})
        other=lambda scheduler:'other';runner.execute_model=other
        with self.assertRaisesRegex(ValueError,'OWNER_CHANGED'):control(worker,'capture_stop',{})
        self.assertIs(runner.execute_model,other)
