import unittest
from types import SimpleNamespace
from fault_injection.failure_boundary import BoundaryState
from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import configure_deployment_acceptance
from demoncat.runtime.vllm_ascend.worker_extension.model_failure import after_real_result
from forced_model_failure import control


class Regions:
    def __init__(self):self.reads=0
    def consumed(self, name):self.reads+=1;return name


class ForcedFailure(unittest.TestCase):
    def worker(self, rank=1):
        worker=SimpleNamespace(rank=rank,model_runner=SimpleNamespace(model=object()))
        authority=configure_deployment_acceptance(worker,source='BLUE_COMBINATION',authorize_operator=lambda p,a:True)
        worker._dcat_suite_test_authority=authority
        state=BoundaryState('native-owner',2,rank,writes_accounted=True)
        provider=SimpleNamespace(regions=Regions(),_model_failure_state=state)
        lease=SimpleNamespace(provider=provider,native_owner=state.owner,generation=2,phase='ATTEMPTED')
        worker._demoncat_worker_fault_runtime=SimpleNamespace(_leases={'external.row2_faulty_requant':lease})
        return worker,provider,state

    def test_one_rank_after_real_consumer_only_and_owned_cleanup(self):
        for rank in (0,1):
            worker,provider,state=self.worker(rank)
            control(worker,'arm',dict(mechanism='external.row2_faulty_requant',ranks=[1]))
            with state.active(),after_real_result():provider.regions.consumed('w')
            provider.regions.consumed('w')
            result=control(worker,'remove',{})
            self.assertEqual(provider.regions.reads,2)
            self.assertEqual(result['fired'],rank==1)
            self.assertNotIn('consumed',vars(provider.regions))
            self.assertEqual(state.first_failure is not None,rank==1)

    def test_product_authority_without_suite_binding_cannot_arm(self):
        worker,provider,state=self.worker();del worker._dcat_suite_test_authority
        with self.assertRaisesRegex(PermissionError,'TEST_AUTHORITY'):
            control(worker,'arm',dict(mechanism='external.row2_faulty_requant',ranks=[1]))
        self.assertNotIn('consumed',vars(provider.regions))

    def test_foreign_wrapper_is_not_removed(self):
        worker,provider,state=self.worker()
        control(worker,'arm',dict(mechanism='external.row2_faulty_requant',ranks=[1]))
        provider.regions.consumed=lambda name:None
        with self.assertRaisesRegex(ValueError,'OWNER_CHANGED'):control(worker,'remove',{})
