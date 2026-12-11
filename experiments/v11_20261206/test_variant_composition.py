import copy
import unittest
from unittest.mock import patch
from fault_injection.b3.component_registry import ComponentRegistry,qualified
from fault_injection.b3.composition_gate import CONDITIONS
from fault_injection.b3.unreviewed_path import UnreviewedPath


class Model:pass


def fixture():
    ref=dict(path='model.py',sha256='a'*64)
    role='decoder.mlp_output'
    protocol=dict(component='output',producer='output',consumers=['norm'],boundary='forward',binding='loaded',recovery='private',source_evidence=[ref])
    proof=dict(source_evidence=[ref],runtime_requirements=[],protocols=[protocol],conditions={k:dict(state='MATCHED',evidence=[ref]) for k in CONDITIONS})
    good=dict(copy.deepcopy(proof),reviewed_internal_names=['good'])
    bad=dict(copy.deepcopy(proof),reviewed_internal_names=['bad']);bad['conditions']['producer_consumer']['state']='ADAPTER_MISSING'
    common=dict(source_evidence=[ref],runtime_requirements=[],reviewed_internal_names=['good','bad'],variant_wiring={'good':good,'bad':bad})
    reg=ComponentRegistry('image',model=Model(),registry={'input_sha256':{},'images':{'image':{'roles':{role:{'protocols':[protocol]}},'model_role_wiring':{qualified(Model):{role:common}}}}})
    return reg,role,ref


class Tests(unittest.TestCase):
    def test_exact_variant_cannot_borrow_sibling_conditions(self):
        reg,role,ref=fixture()
        with patch.object(reg,'source',return_value=ref):
            self.assertTrue(reg.preflight({'scope':role,'name':'good'},[('site',object())])['eligible_for_role_trial'])
            bad=reg.preflight({'scope':role,'name':'bad'},[('site',object())])
            self.assertFalse(bad['eligible_for_role_trial']);self.assertIn('producer_consumer',bad['missing'])
            for name in (None,'good.suffix','foreign'):
                with self.assertRaisesRegex(UnreviewedPath,'VARIANT_COMPOSITION'):
                    reg.preflight({'scope':role,'name':name},[('site',object())])
    def test_variant_requirements_run_before_preflight(self):
        reg,role,ref=fixture();group=reg.rules['model_role_wiring'][qualified(Model)][role]
        group['variant_wiring']['bad']['runtime_requirements']=['unknown_requirement']
        with patch.object(reg,'source',return_value=ref):
            self.assertTrue(reg.preflight({'scope':role,'name':'good'},[('site',object())])['eligible_for_role_trial'])
            with self.assertRaisesRegex(UnreviewedPath,'RUNTIME_REQUIREMENT_UNKNOWN'):
                reg.preflight({'scope':role,'name':'bad'},[('site',object())])
    def test_common_binding_has_no_merged_positive_conditions(self):
        reg,role,ref=fixture()
        with patch.object(reg,'source',return_value=ref):
            self.assertNotIn('conditions',reg.role(role)['model_wiring'])
