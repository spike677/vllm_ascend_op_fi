"""One local role can represent multiple variants. None may issue a DP2 permit."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import torch

from fault_injection.b3 import service_worker as worker
from fault_injection.b3.service_catalogue import (
    PATCH_PRECISION,PATCH_PADDING,PATCH_PREVIOUS,PATCH_CAST,PATCH_NAMES,
)


class LocalVariant(unittest.TestCase):
    def resolve(self, model, names, facts, config=None, target=None):
        identity=dict(replica={'engine':1},runtime=dict(dp=2,**(config or {})))
        with patch.object(worker,'candidate',return_value=(facts,target,object())) as get, \
             patch.object(worker,'permit',side_effect=AssertionError('NO_TRIAL')), \
             patch.object(worker,'trial_checks',side_effect=AssertionError('NO_TRIAL')):
            result=worker.resolve_sites(None,worker.PROFILES[model],names,identity,{})
        self.assertEqual(get.call_count,1)
        for item in result.values():
            self.assertNotIn('permit',item)
            if item['reason']=='DP2_READ_ONLY':
                self.assertTrue(item['candidate_only'])
            else:
                self.assertNotIn('candidate_only',item)
        return result

    def test_visual_shared_role_preserves_linear(self):
        for names in (PATCH_NAMES,tuple(reversed(PATCH_NAMES))):
            for model,op in [('v41','linear'),('q4','conv3d')]:
                facts=dict(dispatch=dict(operation=op),site='proj',witness='archived')
                rows=self.resolve(model,names,facts)
                for key in (PATCH_PRECISION,PATCH_PADDING):
                    expected='DP2_READ_ONLY' if model=='q4' else 'ValueError PATCH_CONV_REQUIRED'
                    self.assertEqual(rows[key]['reason'],expected)
                for key in (PATCH_PREVIOUS,PATCH_CAST):
                    self.assertTrue(rows[key]['candidate_only'])
                self.assertNotIn('reason',facts)
                self.assertTrue(all(r['witness']=='archived' for r in rows.values()))

    def test_capacity_is_per_variant(self):
        shared='b3.row10.batch_scale_crowding'
        single='b3.row10.scale_overestimate'
        for model in ('v41','q4'):
            for capacity in (1,2,8,16):
                r=self.resolve(model,(shared,single),{},dict(capacity=capacity))
                self.assertEqual(r[shared]['reason'],'ValueError SERVICE_SINGLE_SEQUENCE'
                                 if capacity==1 else 'DP2_READ_ONLY')
                self.assertEqual(r[single]['reason'],'DP2_READ_ONLY')
            name='b3.row6.position_clip'
            for n in (None,4096,4097):
                item=self.resolve(model,(name,),{},dict(max_model_len=n))[name]
                self.assertEqual(item['reason'],'DP2_READ_ONLY' if n==4097 else
                                 'ValueError TEXT_TRIGGER_OUTSIDE_CAPACITY')

    def test_scale_replica_validation(self):
        target=NS(weight_scale=torch.ones(8,dtype=torch.bfloat16),weight_scale_fp32=torch.zeros(8))
        name='b3.row21.weight_scale_corruption'
        for model in ('q4','v41'):
            target.weight_scale_fp32.zero_()
            result=self.resolve(model,(name,),{},target=target)
            self.assertEqual(result[name]['reason'],'ValueError QMM_SCALE_FP32')
            target.weight_scale_fp32.fill_(1)
            result=self.resolve(model,(name,),{},target=target)
            self.assertTrue(result[name]['candidate_only'])

    def test_qsa_input_needs_readers_only_for_its_own_variant(self):
        previous='b3.row20.input_buffer_swap'
        other='b3.row10.scale_overestimate'
        with patch.object(worker.service_qsa_input,'inspect_readers',
                          side_effect=ValueError('QSA_UNKNOWN')) as inspect:
            result=self.resolve('q4',(previous,other),dict(witness='original'))
            self.assertEqual(result[previous]['reason'],'ValueError QSA_UNKNOWN')
            self.assertTrue(result[other]['candidate_only'])
            self.assertTrue(self.resolve('v41',(previous,),{})[previous]['candidate_only'])
            self.assertEqual(inspect.call_count,1)
        with patch.object(worker.service_qsa_input,'inspect_readers',
                          return_value=NS(describe=lambda: {'readers':['qkv','index']})):
            r=self.resolve('q4',(previous,other),dict(witness='original'))
            self.assertNotEqual(r[previous]['witness'],r[other]['witness'])
            self.assertNotIn('dispatch',r[other])
            self.assertEqual(r[other]['witness'],'original')
