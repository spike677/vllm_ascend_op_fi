"""Exercise actual Worker transitions on a Runner-owned sampling site."""
import os
import sys
from types import SimpleNamespace as N
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from fault_injection.b3 import service_worker as sw
from fault_injection.b3.service_catalogue import SAMPLING_NAME
from fault_injection.b3.service_sampling import Q4Sampling, V41Sampling
from fault_injection.b3.service_sampling_site import CDF_SITE, EXP_SITE


class RunnerTarget(TestCase):
    def lifecycle(self, q4, *, rollback=False):
        cls, site, profile = ((Q4Sampling, CDF_SITE, 'q4-tp2') if q4 else
                              (V41Sampling, EXP_SITE, 'v41-tp2-ep2'))
        ranks = [0, 1]
        group = N(ranks=ranks, rank_in_group=0)
        modules = {'torch_npu': N(), 'vllm.distributed.parallel_state': N(
            get_tp_group=lambda:group, get_ep_group=lambda:group)}
        sampler = N(sample=lambda: None)
        leaf = N(gumbel_sample=lambda: None, random_sample=lambda: None)
        config = N(parallel_config=N(tensor_parallel_size=2, enable_expert_parallel=not q4),
                   kv_transfer_config=None)
        runner = N(model=torch.nn.Module(), vllm_config=config, sampler=sampler, sample=lambda:None)
        ext = sw.ServiceExtension()
        ext.rank = 0
        ext.model_runner = runner
        ext._dcat_binding = ext._dcat_tap = None
        ext._dcat_measure = False
        ext._dcat_service_identity = dict(profile=profile, boot='boot', tp=ranks,
                                           ep=None if q4 else ranks, async_scheduling=True)
        stamp = dict(action='enable', service='s', owner='o', generation=1)
        data = dict(name=SAMPLING_NAME, boots={'0':'boot'}, stamp=stamp, site=site, permit='p')
        reader = getattr(leaf, cls.leaf_name)
        selected = (dict(site=site,witness='w'), sampler, cls)
        with patch.dict(os.environ, DCAT_SERVICE_PROFILE=profile, VLLM_SERVER_DEV_MODE=''), \
                patch.dict(sys.modules,modules), patch.object(torch, 'npu', Mock(), create=True), \
                patch.object(sw,'candidate',return_value=selected), patch.object(sw,'trial_checks'), \
                patch.object(sw,'permit',return_value='p'), \
                patch('fault_injection.b3.service_sampling_site.inspect_reader',
                      return_value=(runner if q4 else sampler,leaf,reader,lambda:reader)):
            drained=ext.dcat_service('drained',data)
            self.assertTrue(drained['ok'],drained)
            armed=ext.dcat_service('applied',data)
            self.assertTrue(armed.get('armed'),armed)
            runner.sampler=N(sample=lambda:None)
            stage='rolled_back' if rollback else 'drained'
            if not rollback:
                stamp['action']='disable'
            drift=ext.dcat_service(stage,data)
            self.assertFalse(drift['ok'])
            self.assertIn('SERVICE_TARGET_DRIFT',drift['error'])
            runner.sampler=sampler
            # No new activation permission is required for cleanup.
            os.environ.pop('DCAT_SERVICE_PROFILE')
            if not rollback:
                self.assertTrue(ext.dcat_service('drained',data)['ok'])
            off=ext.dcat_service('rolled_back' if rollback else 'applied',data)
            self.assertTrue(off.get('idle_audit'),off)
            self.assertTrue(off['bytes_verified'])
            self.assertIs(getattr(leaf,cls.leaf_name),reader)

    def test_qwen(self):
        self.lifecycle(True)

    def test_deepseek(self):
        self.lifecycle(False)

    def test_rollback(self):
        for q in (True, False):
            with self.subTest(q4=q):
                self.lifecycle(q, rollback=True)
