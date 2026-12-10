"""Common binder tests use the SHA-pinned frozen c22 oracle, never itself."""
import json,os,types,unittest
from pathlib import Path
import torch
from fault_injection.b3.model_roles import SemanticTargets
from fault_injection.b3.survey_compare import reference_class
from fault_injection.b3.recipes import RECIPES
from test_model_roles import model_fixture,Unit
from test_p3_live_roles import graph

ROLE='decoder.input_and_post_attention_norm'
def candidate(anchor,slot,path,role=ROLE):
    return {'schema':'dcat.role-candidates.v1','candidates':[dict(role=role,anchor=anchor,slot=slot,path=path)]}

class RMSNorm(Unit):pass
class BindingTests(unittest.TestCase):
    def test_three_sources_same_object_and_no_validation_grant(self):
        model,runner=model_fixture();l=model.language_model.model.layers[0]
        l.input_layernorm=RMSNorm();anchor='language_model.model.layers.0';path=anchor+'.input_layernorm'
        r=SemanticTargets(model,runner=runner,candidates=candidate(anchor,'input_layernorm',path))
        r.resolve(ROLE);record=next(x for x in r.binding_reports[ROLE] if x.get('site')==path)
        self.assertEqual(record['sources'],['reviewed_family_profile','structural_rule','user_json'])
        self.assertEqual(record['binding_progress'],'bound');self.assertFalse(record['validated'])
        self.assertFalse(record['qualification_granted'])

    def test_renamed_norm_is_discovered_and_ambiguous_candidates_not_selected(self):
        model,runner=model_fixture();l=model.language_model.model.layers[0]
        l.renamed=RMSNorm();del l.input_layernorm
        r=SemanticTargets(model,runner=runner);pairs=r.resolve(ROLE)
        self.assertIn(l.renamed,[m for _,m in pairs])
        l.second=RMSNorm();r=SemanticTargets(model,runner=runner);pairs=r.resolve(ROLE)
        self.assertNotIn(id(l.renamed),[id(m) for _,m in pairs]);self.assertNotIn(id(l.second),[id(m) for _,m in pairs])
        self.assertTrue(any(x.get('reason')=='MULTIPLE_LIVE_OBJECTS' for x in r.binding_reports[ROLE]))
        self.assertIn(l.post_attention_layernorm,[m for _,m in pairs])

    def test_json_cannot_assert_pass_or_select_foreign_layer_or_wrong_geometry(self):
        model,runner=model_fixture();anchor='language_model.model.layers.0'
        row=candidate(anchor,'input_layernorm',anchor+'.input_layernorm');row['candidates'][0]['validated']=True
        with self.assertRaisesRegex(ValueError,'FIELDS'):SemanticTargets(model,candidates=row)
        row=candidate(anchor,'input_layernorm','language_model.model.layers.1.input_layernorm')
        with self.assertRaisesRegex(ValueError,'WRONG_PARENT'):SemanticTargets(model,candidates=row).resolve(ROLE)
        l=model.language_model.model.layers[0];l.input_layernorm.weight=torch.nn.Parameter(torch.ones(2,2))
        with self.assertRaisesRegex(ValueError,'NORM_GEOMETRY'):SemanticTargets(model).resolve(ROLE)

    def test_renamed_activation_is_discovered_without_expert_fallback(self):
        model,runner=model_fixture();mlp=model.language_model.model.layers[0].mlp
        del mlp.act_fn;mlp.renamed=type('SiluAndMul',(Unit,),{})()
        r=SemanticTargets(model,runner=runner)
        pairs=r.resolve('decoder.swiglu_output')
        self.assertEqual(len(pairs),8);self.assertIs(pairs[0][1],mlp.renamed)

    def test_quant_json_cannot_bypass_layout_and_int8_is_not_enough(self):
        model,runner=model_fixture();path='language_model.model.layers.0.new_projection';l=model.language_model.model.layers[0]
        l.new_projection=Unit();l.new_projection.weight=torch.nn.Parameter(torch.ones(8,8,dtype=torch.int8),requires_grad=False)
        row=candidate(path,'projection',path,'decoder.dynamic_quant_projection')
        with self.assertRaisesRegex(ValueError,'LAYOUT_UNPROVEN'):SemanticTargets(model,candidates=row).resolve('decoder.dynamic_quant_projection')
        facts={path:dict(quantized_dtype='torch.int8',scale_present=True,same_frame_exact_view_to_matmul=True)}
        r=SemanticTargets(model,candidates=row,facts=facts);self.assertIn(path,[p for p,_ in r.resolve('decoder.dynamic_quant_projection')])
        self.assertFalse(next(x for x in r.binding_reports['decoder.dynamic_quant_projection'] if x.get('site')==path)['validated'])

    def test_column_projection_excludes_vision_even_with_explicit_candidate(self):
        from test_model_roles import ColumnParallelLinear
        model,runner=model_fixture();model.visual.foreign=ColumnParallelLinear()
        role='decoder.local_column_projection'
        r=SemanticTargets(model,runner=runner)
        pairs=r.resolve(role)
        self.assertTrue(pairs)
        self.assertTrue(all(p.startswith('language_model.model.layers.') for p,_ in pairs))
        hint=candidate('visual.foreign','projection','visual.foreign',role)
        with self.assertRaisesRegex(ValueError,'WRONG_PARENT|TEXT_DECODER_PARENT'):
            SemanticTargets(model,runner=runner,candidates=hint).resolve(role)

    def test_full_visual_inventory_target_parity(self):
        root=Path(os.environ['DCAT_P3_FACTS_ROOT'])
        path=root/'.codex-tmp/contracts-evidence/ca03-readonly-w03/survey-before.json'
        raw=json.loads(path.read_bytes());compared=0
        for rank in raw['ranks']:
            model,modules=graph(rank['model_capabilities']);runner=types.SimpleNamespace(sampler=Unit())
            old=reference_class()(model,modules,runner);new=SemanticTargets(model,modules,runner)
            for name,d in RECIPES.items():
                if d['kind']=='communication':continue
                expected=old.resolve(d['scope'])
                if d['scope']=='decoder.local_column_projection':
                    expected=[(p,m) for p,m in expected if any(p.startswith(next(p for p,m in modules.items() if m is l)+'.') for l in old.layers)]
                self.assertEqual(new.resolve(d['scope']),expected,name)
                compared+=1
        self.assertEqual(compared,130) # 65 internal model recipes x 2 ranks; two TP routes separate.

    def test_recorded_qwen38_targets_against_independent_frozen_source(self):
        root=Path(os.environ['DCAT_P3_FACTS_ROOT']);raw=json.loads((root/'.codex-tmp/v2-20261209/qwen38-w05/survey-before.json').read_bytes())
        old_class=reference_class();compared=[];missing=[]
        for rank in raw['ranks']:
            model,modules=graph(rank['model_capabilities']);runner=types.SimpleNamespace(sampler=Unit())
            old=old_class(model,modules,runner);new=SemanticTargets(model,modules,runner)
            for name,d in RECIPES.items():
                if d['kind']=='communication':missing.append((rank['rank'],name,'actual TP object absent from module inventory'));continue
                try:expected=old.resolve(d['scope'])
                except ValueError:
                    missing.append((rank['rank'],name,'text inventory lacks target'));continue
                actual=new.resolve(d['scope'])
                self.assertEqual([(p,id(m),type(m)) for p,m in actual],[(p,id(m),type(m)) for p,m in expected],name)
                compared.append((rank['rank'],name))
        self.assertGreater(len(compared),100)
        self.assertTrue(missing) # This fixture is explicitly not all 65 live targets.

if __name__=='__main__':unittest.main()
