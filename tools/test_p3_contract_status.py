import unittest
from generate_p3_contract_status import state_for, valid_live, summarize, completion_units, DEPLOYMENTS


def passed():
    return dict(status='INDEPENDENTLY_PASSED',same_instance_bitwise_restored=True,
        audit_zero=True,consumer_verification='HIT_AND_CONSUMER_PROVEN',
        counts=[dict(rank=r,failed=0,consumed=1) for r in (0,1)])


class ContractsTest(unittest.TestCase):
    def test_missing_rank_or_failed_recovery_cannot_qualify(self):
        r=passed();self.assertTrue(valid_live(r))
        r['counts'].pop();self.assertFalse(valid_live(r))
        r=passed();r['same_instance_bitwise_restored']=False
        self.assertFalse(valid_live(r))

    def test_proxy_never_upgraded_by_runtime_pass(self):
        v=dict(public_name='proxy',static_conformance='效果代理',difference='different object',contract_evidence=[])
        live={d:{} for d in DEPLOYMENTS};live['original_026']['proxy']=dict(passed=True,evidence={})
        state=state_for(v,'original_026',live,dict(new_model_fia_not_applicable_rows=[]))
        self.assertEqual(state['conformance'],'效果代理')
        self.assertEqual(state['execution'],'实机复核通过')

    def test_old_deployment_cannot_qualify_new_model(self):
        v=dict(public_name='activation.zero',contract_evidence=[])
        live={d:{} for d in DEPLOYMENTS};live['original_026'][v['public_name']]=dict(passed=True,evidence={})
        policy=dict(new_model_fia_not_applicable_rows=[26,28,35,33])
        self.assertEqual(state_for(v,'original_026',live,policy,generic=True)['conformance'],'限定范围满足')
        self.assertEqual(state_for(v,'new_model_new_image',live,policy,generic=True)['conformance'],'未验证')
        # Historical row-level blanket exclusions do not apply under PLAN-v1.1.
        self.assertEqual(state_for(v,'new_model_new_image',live,policy,row=33)['conformance'],'未验证')

    def test_runtime_pass_alone_is_not_historical_mechanism_proof(self):
        v=dict(public_name='name',static_conformance='未验证',contract_evidence=[])
        live={d:{} for d in DEPLOYMENTS};live['original_026']['name']=dict(passed=True,evidence={})
        state=state_for(v,'original_026',live,dict(new_model_fia_not_applicable_rows=[]))
        self.assertEqual(state['conformance'],'未验证')

    def test_shared_public_name_requires_internal_variant_identity(self):
        v=dict(public_name='vision.compute_precision',internal_name='variant_a',
               ambiguous_public_name=True,contract_evidence=[])
        live={d:{} for d in DEPLOYMENTS}
        live['original_026'][v['public_name']]=dict(passed=True,evidence={},result={'internal_name':'variant_b'})
        state=state_for(v,'original_026',live,dict(new_model_fia_not_applicable_rows=[]))
        self.assertEqual(state['execution'],'未验证')

    def test_runtime_pass_does_not_invent_framework_component(self):
        v=dict(contract_axes={'object':'reference object'},current_scope='actual role',difference='different timing',
            deployments={d:dict(conformance='效果代理',execution='实机复核通过',evidence=[]) for d in DEPLOYMENTS})
        units=completion_units(v,{'deployments':{d:{} for d in DEPLOYMENTS}})
        self.assertIsNone(units['original_026']['component']['value'])
        self.assertEqual(units['original_026']['component']['status'],'unknown')
        self.assertEqual(units['original_026']['object']['implementation_scope'],'actual role')

    def test_binding_gap_is_not_contract_inapplicability(self):
        v=dict(public_name='weight.requant_bias',contract_evidence=[])
        live={d:{} for d in DEPLOYMENTS}
        policy=dict(new_model_fia_not_applicable_rows=[],new_model_binding_gap_names=[v['public_name']],
            new_model_scope_evidence={'reason':'current binding only'})
        result=state_for(v,'new_model_new_image',live,policy,row=2)
        self.assertEqual(result['conformance'],'未验证')
        self.assertEqual(result['current_binding'],'未实现')

    def test_absence_is_variant_specific_and_needs_evidence(self):
        v=dict(public_name='exact.old.fia',contract_evidence=[])
        live={d:{} for d in DEPLOYMENTS}
        review=dict(state='不适用',reason='reviewed operator absent',evidence=[{'path':'source-proof'}])
        policy=dict(new_model_variant_applicability={v['public_name']:review})
        self.assertEqual(state_for(v,'new_model_new_image',live,policy,row=33)['conformance'],'不适用')
        v['public_name']='another.variant'
        self.assertEqual(state_for(v,'new_model_new_image',live,policy,row=33)['conformance'],'未验证')


if __name__=='__main__':unittest.main()
