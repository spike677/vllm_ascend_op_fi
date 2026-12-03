import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from environment_review_capture import recipes,capture,compile_document


class Norm:
    def forward(self,x):raise AssertionError('Read-only capture must not execute')
    def forward_oot(self,x,residual=None):raise AssertionError('Read-only capture must not execute')


class EnvironmentReviewCapture(unittest.TestCase):
    def test_alias_and_persistent_targets_do_not_point_to_active_wrappers(self):
        def row(name,targets):return dict(l3=dict(mechanism=name,resolved_targets=targets))
        self.assertEqual(recipes(row('15.alias_detach',['layers.3.self_attn.attn']))[0]['module_path'],'layers.3.self_attn')
        self.assertEqual(recipes(row('external.row14_int8_token_post',['layers.3.self_attn.attn']))[0]['attribute'],'impl.forward')
        self.assertEqual(recipes(row('17.spatial_padding',['patch_embed.proj']))[0]['module_path'],'visual.patch_embed.proj')
        self.assertEqual(recipes(row('external.row12_lm_head_weight',['language_model.lm_head.weight']))[0]['module_path'],'language_model.lm_head')

    def test_capture_requires_previously_pinned_source_and_blue_authority(self):
        norm=Norm();worker=NS(rank=0,model_runner=NS(model=NS(named_modules=lambda:iter([('norm',norm)]))))
        reference=dict(records=[dict(l3=dict(mechanism='18.api_half',resolved_targets=['norm']),
                                     environment=dict(cann='9.1.0',torch='2.10',torch_npu='2.10'))])
        inventory=dict(files={'test_environment_review_capture.py':{}})
        # Inventory path namespace is package/relative.py; __module__ is a
        # single test module here, so inject a matching module namespace only.
        observed=dict(module='fixture.norm',qualname='Norm.forward',signature='(self, x)',source_sha256='a'*64)
        inventory=dict(files={'fixture':{'norm.py':'a'*64}})
        authority=NS(source='BLUE_COMBINATION')
        path='demoncat.runtime.vllm_ascend.worker_extension.'
        with patch(path+'deployment_authorization.authority_for',return_value=authority),patch(path+'qwen38.bootstrap.idle'),patch('environment_review_capture.observe_callable',return_value=observed):
            result=capture(worker,reference,inventory,review_sha256='b'*64)
            self.assertEqual(len(result['technical_review']['18.api_half']['targets']),2)
            self.assertFalse(result['qualification_granted'])
            inventory['files']['fixture']['norm.py']='0'*64
            rejected=capture(worker,reference,inventory,review_sha256='b'*64)
            self.assertTrue(all('NOT_PREVIOUSLY_PINNED' in e['code'] for e in rejected['errors']))
            with self.assertRaisesRegex(ValueError,'ERRORS_CANNOT_REGISTER'):
                compile_document(reference,[rejected,dict(rejected,rank=1)],runtime_sha256='a'*64,implementation_sha256='b'*64,transition={})
            authority.source='YELLOW_DEDICATED_INSTANCE'
            with self.assertRaises(PermissionError):capture(worker,reference,inventory,review_sha256='b'*64)

    def test_cross_rank_capture_difference_cannot_compile(self):
        for rows in ([dict(rank=0,technical_review={})],
                     [dict(rank=0,technical_review={'x':1}),dict(rank=1,technical_review={'x':2})]):
            with self.assertRaisesRegex(ValueError,'TWO_RANK'):
                compile_document({},rows,runtime_sha256='a'*64,implementation_sha256='b'*64,transition={})

    def test_fused_norm_alias_keeps_exact_object_path(self):
        from demoncat.runtime.vllm_ascend.worker_extension.environment_admission import observe_callable
        norm=Norm();attention=NS(fused=NS(q_norm=norm))
        worker=NS(model_runner=NS(model=NS(named_modules=lambda:iter([('layers.3.self_attn',attention)]))))
        targets=recipes(dict(l3=dict(mechanism='18.api_half',resolved_targets=['layers.3.self_attn.fused.q_norm'])))
        self.assertEqual([t['attribute'] for t in targets],['fused.q_norm.forward','fused.q_norm.forward_oot'])
        for target in targets:self.assertEqual(observe_callable(worker,target)['module'],__name__)
        attention.fused.q_norm=NS(forward=lambda x:x,forward_oot=norm.forward_oot)
        # A changed callable still has a different pinned source identity.
        self.assertNotEqual(observe_callable(worker,targets[0])['qualname'],'Norm.forward')
