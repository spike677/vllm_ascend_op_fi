"""Check CPython event lifetime, exact receiver and an idle DP participant."""
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from dcatpfi_tools.service_ep_observer import Calls
from dcatpfi_tools import service_discovery as discovery


class Expert:
    def _select_experts(self):
        return 11

    def forward_impl(self, hidden_states):
        num_source_tokens = hidden_states.shape[0]
        moe_comm_method = NS(token_dispatcher=None)
        enable_force_load_balance = False
        self._select_experts()
        routed_out = hidden_states
        return routed_out


class Runner:
    def execute_model(self, layer, value, scheduler_output, dummy_run=False, is_profile=False):
        return layer.forward_impl(value)


@unittest.skipUnless(hasattr(sys,'monitoring'), 'Requires CPython monitoring')
class Observer(unittest.TestCase):
    def test_no_mutation_and_slot_release(self):
        runner, layer, x = Runner(), Expert(), NS(shape=[3,2048])
        proof = Calls(runner,layer)
        proof.codes = {getattr(Expert,k).__code__:k for k in ('forward_impl','_select_experts')}
        proof.start()
        slot = proof.slot
        try:
            batch = NS(total_num_scheduled_tokens=3,num_scheduled_tokens={'private':2,'second':1})
            self.assertIs(runner.execute_model(Expert(),x,batch),x)
            self.assertEqual(proof.total,0)
            self.assertIs(runner.execute_model(layer,x,batch),x)
            self.assertIs(runner.execute_model(layer,x,batch,True),x)
            self.assertEqual(proof.report()['rows'],[])
        finally:
            proof.stop()
        proof.stop()
        self.assertIsNone(sys.monitoring.get_tool(slot))
        first,second = proof.report()['rows']
        self.assertEqual(proof.errors,[])
        self.assertNotIn('private',str(first))
        self.assertEqual(first['events'],[dict(call='_select_experts')])
        self.assertEqual(first['scheduler']['counts'],[2,1])
        self.assertFalse(first['scheduler']['dummy'])
        self.assertTrue(second['scheduler']['dummy'])
        runner.execute_model(layer,x,batch)
        self.assertEqual(proof.total,2)

    def test_source_guard(self):
        with self.assertRaisesRegex(ValueError, 'EP_SOURCE'):
            Calls(None,None).watch(__name__,'Expert',('forward_impl',))

    def test_entry_is_explicit(self):
        args=NS(worker_extension_cls='dcatpfi_tools.service_ep_observer.ObserverWorker',
                middleware=[discovery.MIDDLEWARE], enforce_eager=True, pipeline_parallel_size=1,
                data_parallel_size=2,tensor_parallel_size=1,enable_expert_parallel=True)
        env=dict(DCAT_DISCOVERY_FINAL='before_stop',DCAT_DISCOVERY_DIR='/evidence',
                 DCAT_SERVICE_PROFILE='q4',DCAT_DISCOVERY_SCOPE='catalogue')
        with patch.dict(os.environ,env,clear=True):
            with self.assertRaisesRegex(ValueError,'ENTRIES'):
                discovery.validate(args)
            os.environ['DCAT_DISCOVERY_EP']='q4-dp2-tp1-ep2'
            discovery.validate(args)
            args.tensor_parallel_size=2
            with self.assertRaisesRegex(ValueError,'EP_SCOPE'):
                discovery.validate(args)

class ReaderEvidence(unittest.TestCase):
    def test_dummy_nonfinite_and_signed_positions(self):
        import torch
        from dcatpfi_tools.service_ep_observer import observed_combine, observed_dispatch
        scores = torch.tensor([[1.,2.,float('nan'),float('inf'),float('-inf'),0.,0.,0.],
                               [0.,0.,0.,0.,1.,2.,3.,4.]])
        addresses = torch.arange(16, dtype=torch.int32).neg()
        original = scores.view(torch.int32).clone()
        md = NS(topk_weights=scores, expanded_row_idx=addresses)
        data = NS(topk_weights=scores, topk_ids=torch.arange(16).reshape(2,8),
                  routing=NS(apply_router_weight_on_input=False))
        before, after = {}, {}
        observed_dispatch(before,data,NS(combine_metadata=md))
        observed_combine(after,scores.bfloat16(),addresses)
        self.assertEqual(before['converted'],after['weights'])
        self.assertEqual(before['expanded_digest'],after['expanded_digest'])
        self.assertEqual(after['expanded'],addresses.tolist())
        self.assertEqual(after['finite'][0],[True,True,False,False,False,True,True,True])
        self.assertEqual(after['effective'][0][2:5],[True,True,True])
        self.assertEqual([after['weights'][k] for k in ('nan','posinf','neginf')], [[1,0]]*3)
        self.assertTrue(torch.equal(original,scores.view(torch.int32)))
        with self.assertRaisesRegex(ValueError,'EP_PERMUTATION'):
            observed_combine({},scores,addresses[:8])

    def test_observer_limits(self):
        import torch
        from dcatpfi_tools.service_ep_observer import observe_rows, ROWS
        for s in [(0,8),(ROWS+1,8),(2,7)]:
            with self.assertRaisesRegex(ValueError,'EP_MATRIX'):
                observe_rows(torch.zeros(s),8)
