import ast,hashlib,json,types,unittest
from pathlib import Path
import torch
from fault_injection.b3.recipes import RECIPES,recipe,SemanticTargets
from fault_injection.b3.group import Group
from fault_injection.b3.model_profile import feature_profile,resolve_record,stored,mechanism_declaration
from dcatpfi_tools.b3_public_names import PUBLIC


class AscendW8A8DynamicLinearMethod:pass


class Unit(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.ones(8),requires_grad=False)
    def forward(self,x):return x


class ColumnParallelLinear(Unit):
    def __init__(self,rank=0,width=8):
        super().__init__();self.quant_method=types.SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod())
        self.gather_output=False;self.input_size_per_partition=width
        self.weight=torch.nn.Parameter(torch.ones((4+rank,8),dtype=torch.int8),requires_grad=False)


def model_fixture(rank=0,visual=True):
    m=Unit();m.language_model=Unit();language=m.language_model
    language.model=Unit();language.model.layers=torch.nn.ModuleList()
    language.lm_head=ColumnParallelLinear(rank);language.lm_head.quant_method=types.SimpleNamespace()
    shared_rope=Unit();shared_rope.cos_sin_cache=torch.ones((16,4))
    for i in range(8):
        l=Unit();l.input_layernorm=Unit();l.post_attention_layernorm=Unit();l.mlp=Unit()
        l.mlp.act_fn=Unit();l.mlp.down_proj=ColumnParallelLinear(rank);l.mlp.gate_up_proj=ColumnParallelLinear(rank,4)
        if i%4==3:
            l.self_attn=Unit();l.self_attn.o_proj=ColumnParallelLinear(rank)
            l.self_attn.qkv_proj=ColumnParallelLinear(rank);l.self_attn.rotary_emb=shared_rope
            l.self_attn.attn=Unit()
        else:
            l.linear_attn=Unit();l.linear_attn.out_proj=ColumnParallelLinear(rank)
        language.model.layers.append(l)
    if visual:
        m.visual=Unit();m.visual.patch_embed=Unit();m.visual.patch_embed.proj=torch.nn.Conv3d(3,4,(2,16,16),stride=(2,16,16)).eval()
    m.config=types.SimpleNamespace(text_config=types.SimpleNamespace(vocab_size=32,rope_parameters={'rope_type':'default'}))
    return m,types.SimpleNamespace(sampler=Unit())


def oracle():
    p=Path(__file__).parent/'fixtures/c22-recipes.txt'
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==p.with_suffix('.sha256').read_text().strip()
    tree=ast.parse(raw);nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ('SemanticTargets','native_projection_width')]
    namespace={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),namespace)
    return namespace['SemanticTargets'],nodes


class ModelRolesTests(unittest.TestCase):
    def test_native_geometry_unchanged_and_resolver_uses_only_common_binder(self):
        _,nodes=oracle();import fault_injection.b3.model_roles as module
        new=ast.parse(Path(module.__file__).read_text())
        expected=next(n for n in nodes if n.name=='native_projection_width')
        actual=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name==expected.name)
        self.assertEqual(ast.dump(expected),ast.dump(actual))
        cls=next(n for n in new.body if isinstance(n,ast.ClassDef))
        resolve=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='resolve')
        self.assertEqual(ast.unparse(resolve.body[0]),'return self.binding.resolve(role)')

    def test_every_public_and_internal_recipe_per_rank_target_matches_c22(self):
        old,_=oracle()
        expanded=[n for v in PUBLIC.values() for n in v['internal_names']]
        self.assertEqual(len(PUBLIC),65);self.assertEqual(len(expanded),67)
        self.assertEqual(set(expanded),set(RECIPES))
        for rank in (0,1):
            model,runner=model_fixture(rank);modules=dict(model.named_modules())
            before=old(model,modules,runner);after=SemanticTargets(model,modules,runner)
            for name in expanded:
                definition,sha=recipe(name)
                if definition['kind']=='communication':continue # Runtime uses the actual TP object, not a model module.
                a=before.resolve(definition['scope']);b=after.resolve(definition['scope'])
                self.assertEqual([(n,id(m),type(m)) for n,m in a],[(n,id(m),type(m)) for n,m in b],name)
                self.assertEqual(before.exclusions,after.exclusions)
                result=resolve_record(SemanticTargets(model,modules,runner),definition,sha,group=Group((0,1),rank))
                self.assertEqual([v['path'] for v in result['targets']],[n for n,_ in a],name)
                self.assertEqual(result['declaration']['parameters'],definition)
                self.assertEqual(result['rank'],rank)
                self.assertFalse(result['qualification_granted'])
            paths=[n for n,_ in after.resolve('attention.rope')]
            self.assertEqual(len(paths),2);self.assertNotEqual(*paths)

    def test_visual_aliases_same_path_and_parameters_not_just_same_count(self):
        model,runner=model_fixture();resolver=SemanticTargets(model,runner=runner)
        aliases=PUBLIC['vision.compute_precision']['internal_names']
        self.assertEqual(len(aliases),3)
        results=[resolve_record(resolver,*recipe(n)) for n in aliases]
        self.assertTrue(all(r['targets']==results[0]['targets'] for r in results))
        self.assertEqual({r['declaration']['handler'] for r in results},{'compute_precision','operand_cast'})
        self.assertEqual({r['declaration']['parameters']['row'] for r in results},{16,20,32})

    def test_absent_visual_and_noniterable_experts_are_not_success(self):
        model,runner=model_fixture(visual=False);resolver=SemanticTargets(model,runner=runner)
        r=resolve_record(resolver,*recipe(PUBLIC['vision.compute_precision']['internal_names'][0]))
        self.assertNotEqual(r['status'],'RESOLVED')
        layer=model.language_model.model.layers[0];del layer.mlp.act_fn;layer.mlp.experts=Unit()
        r=resolve_record(resolver,*recipe('b3.row3.activation_precision'))
        self.assertEqual(r['status'],'RESOLVED')
        self.assertEqual(len(r['targets']),7)
        self.assertTrue(any(x.get('reason')=='B3_MOE_ACTIVATION_ADAPTER_REQUIRED' for x in resolver.binding_reports['decoder.swiglu_output']))

    def test_profile_uses_actual_structure_and_preserves_unknown_groups(self):
        model,runner=model_fixture();resolver=SemanticTargets(model,runner=runner)
        profile=feature_profile(resolver,group=Group((8,12),1))
        self.assertEqual(profile['tp']['members'],[8,12]);self.assertIsNone(profile['ep']);self.assertIsNone(profile['cp'])
        self.assertEqual(sum(row['attention']==['full_attention'] for row in profile['layers']),2)
        self.assertEqual(sum(row['attention']==['linear_attention'] for row in profile['layers']),6)
        self.assertTrue(profile['vision'])
        class Trap:
            @property
            def config(self):raise AssertionError('getter invoked')
        self.assertIsNone(stored(Trap(),'config'))

    def test_runtime_group_missing_does_not_infer_from_tp_count(self):
        model,runner=model_fixture();resolver=SemanticTargets(model,runner=runner)
        names=[n for n,v in RECIPES.items() if v['kind']=='communication']
        self.assertEqual(len(names),2)
        for name in names:
            definition,sha=recipe(name)
            self.assertEqual(resolve_record(resolver,definition,sha)['status'],'NEEDS_ADAPTATION')


if __name__=='__main__':unittest.main()
