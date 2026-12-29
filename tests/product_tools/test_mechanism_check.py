import json
from copy import deepcopy
from pathlib import Path
import unittest

from tools.service_release.mechanism_check import original_rows, edge_map
from tools.service_validation.contract_trace import product
from tools.service_validation.implementation_map import locations
from fault_injection.b3 import service_projection_plan
from fault_injection.b3.service_quant_roles import semantics


class MechanismCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base=Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207'
        cls.source=(base/'fault-contracts-41.source.json').read_bytes()
        cls.causal=json.loads((base/'v4-blue-20261214/service20/causal-inputs.json').read_bytes())

    def test_product_tools_revision(self):
        from unittest.mock import patch
        from tools.service_release import build
        p,t='1'*40,'2'*40
        self.assertEqual(build.tool_revision(None,p,None),p)
        with patch.object(build.inventory,'commit',return_value=t), \
             patch.object(build.inventory,'git',return_value=b'') as compare:
            self.assertEqual(build.tool_revision(None,p,t),t)
            self.assertTrue(set(build.inventory.BUILD_INPUTS).issubset(compare.call_args.args))
            compare.return_value=b'fault_injection/b3/service_expert_join.py'
            with self.assertRaisesRegex(ValueError,'PRODUCT_INPUT_DRIFT'):
                build.tool_revision(None,p,t)

    def test_reject_missing_mixed_or_repeated(self):
        for edit,reason in (('skip','ROW_SET'),('repeat','ROW_SET'),('original','REFERENCE'),
                            ('predicate','MISSING_principle'),('reader','MISSING_semantic_site'),
                            ('binding','BINDING_SCOPE')):
            x=deepcopy(self.causal)
            rows=x['rows']
            if edit=='skip':
                rows.pop(39)
            if edit=='repeat':
                rows[0]=rows[1]
            if edit=='original':
                rows[20]['source']=rows[1]['source']
            if edit=='predicate':
                rows[1]['principle'].pop('prior_invariants')
            if edit=='reader':
                rows[12]['semantic_site']['first_and_later_consumers']=''
            if edit=='binding':
                rows[6]['prior_bindings'].pop('q4')
            with self.assertRaisesRegex(ValueError,reason):
                original_rows(x,self.source)
        with self.assertRaisesRegex(ValueError,'SOURCE_DRIFT'):
            original_rows(self.causal,self.source+b' ')

    def test_operator_and_binding_distinctions(self):
        from tools.service_validation.implementation_map import analysis,reviewed_attributes
        labels=reviewed_attributes()
        self.assertEqual((len(labels),len(set(labels.values()))),(41,16))
        models=product()
        pairs={m:{d['public']:analysis(m,d) for d in desc.values()} for m,desc in models.items()}
        for public,distinct in (('sampling.noise_bias',True),('kv.misdirect.previous_seed',True),
                ('kv.misdirect.in_block',False),('kv.tail_corruption',False),
                ('kv.key_quant.int4.token_post',False),('projection.nonfinite',False)):
            left,right=(pairs[m][public] for m in ('q4','v41'))
            self.assertEqual(left['primitive_id']!=right['primitive_id'],distinct)
            self.assertNotEqual(left['reason'],right['reason'])
        sample=next(d for d in models['q4'].values() if d['row']==24)
        self.assertEqual(analysis('q4',sample)['attributes'],['采样随机性错误','索引与映射错误'])
        with self.assertRaisesRegex(ValueError,'VARIANT_DRIFT'):
            analysis('v41',sample)
        with self.assertRaisesRegex(ValueError,'VARIANT_DRIFT'):
            analysis('q4',dict(sample,semantic_version='3.1.0'))

    def test_separate_variants_and_missing_site(self):
        class Names:
            def references(self,refs):
                return refs.split()
        rows=original_rows(self.causal,self.source)
        variants=product()['q4']
        p=Path(service_projection_plan.__file__).with_name(service_projection_plan.RESOURCE)
        inventory=service_projection_plan.validate(json.loads(p.read_bytes()))
        quant={x['name']:(x,semantics(x['name'])) for x in inventory['contracts']}
        def check():
            return edge_map('q4',rows,variants,locations(),Names(),quant)
        report=check()
        self.assertEqual(len(report),41)
        self.assertEqual(len(report[19]['variants']),2)
        self.assertEqual(sum('edge' in x for x in report[19]['variants']),1)
        self.assertEqual(len({x['edge'] for x in report[9]['variants']}),2)
        self.assertEqual(report[32]['status'],'no_catalogue_variant')
        self.assertEqual(report[32]['variants'],[])
        variants['b3.row2.weight_requant']['gain']=96.0
        with self.assertRaisesRegex(ValueError,'QUANT_RELATION'):
            check()
        variants['b3.row2.weight_requant']['gain']=96
        quant['b3.row31.scale_transfer_corruption'][1]['unit']='producer'
        with self.assertRaisesRegex(ValueError,'QUANT_RELATION'):
            check()
