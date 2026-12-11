import hashlib
from pathlib import Path
import tempfile
import unittest
from framework_analysis.sources import SourceTree
from framework_analysis.discovery import discover
from framework_analysis.graph import graph


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name); self.files={}
        self.addCleanup(self.temp.cleanup)

    def put(self, module, code, package=False):
        rel=module.replace('.', '/')+('/__init__.py' if package else '.py')
        path=self.root/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(code,encoding='utf8')
        self.files[rel]=hashlib.sha256(path.read_bytes()).hexdigest()

    def tree(self):return SourceTree(self.root,self.files)

    def test_chained_nested_calls_have_unique_ids_and_outer_value_producer(self):
        self.put('pkg','''class Model:
 def forward(self,x):
  y=factory().transform(x)
  consume(y)
''')
        result=graph(self.tree(),'pkg.Model')
        calls=result['calls'];self.assertEqual(len({c['id'] for c in calls}),len(calls))
        outer=next(c for c in calls if c['callee']=='factory().transform')
        inner=next(c for c in calls if c['callee']=='factory')
        self.assertNotEqual(outer['id'],inner['id'])
        edges=[e for e in result['data_flow'] if e['variable']=='y']
        self.assertTrue(edges);self.assertTrue(all(e['producer']==outer['id'] for e in edges))

    def test_explicit_decoder_class_argument_is_traversed_not_activated(self):
        self.put('pkg','''class Decoder:
 def forward(self,x): return consume(x)
class Model:
 def __init__(self):
  if configured:
   self.layers=make_layers(layer_type=Decoder)
''')
        result=graph(self.tree(),'pkg.Model')
        self.assertIn('pkg.Decoder',[c['symbol'] for c in result['classes']])
        call=next(c for c in result['calls'] if c['callee']=='make_layers')
        entry=call['class_arguments'][0]
        self.assertEqual(entry['conditions'],['configured'])
        self.assertEqual(entry['activation'],'CONFIGURATION_AND_FACTORY_JOIN_REQUIRED')
        self.assertFalse(result['qualification_granted'])

    def test_shadowed_factory_class_parameter_not_inferred_from_global(self):
        self.put('pkg','''class Decoder: pass
class Model:
 def __init__(self,Decoder): self.layers=make_layers(Decoder)
''')
        result=graph(self.tree(),'pkg.Model')
        self.assertNotIn('pkg.Decoder',[c['symbol'] for c in result['classes']])

    def test_alias_reexport_relative_import_and_mro(self):
        self.put('pkg.layers','class Base: pass\nclass Layer(Base):\n def forward(self,x): return x\n')
        self.put('pkg.entry','from .layers import Layer as Renamed\nAlias = Renamed\n')
        self.put('pkg','from .entry import Alias as Public\n',package=True)
        tree=self.tree();result=tree.resolve('pkg.Public')
        self.assertEqual(result['symbol'],'pkg.layers.Layer')
        self.assertEqual(tree.inheritance('pkg.Public')['mro'],['pkg.layers.Layer','pkg.layers.Base','builtins.object'])
        self.assertEqual(tree.resolve('pkg.Public.forward')['kind'],'FunctionDef')

    def test_diamond_mro_and_unknown_base_not_fabricated(self):
        self.put('pkg','class A: pass\nclass B(A): pass\nclass C(A): pass\nclass D(B,C): pass\nclass Unknown(External): pass\n')
        tree=self.tree()
        self.assertEqual(tree.inheritance('pkg.D')['mro'],['pkg.D','pkg.B','pkg.C','pkg.A','builtins.object'])
        self.assertIsNone(tree.inheritance('pkg.Unknown')['mro'])

    def test_sha_drift_and_source_path_rejected(self):
        self.put('pkg','class Model: pass\n');(self.root/'pkg.py').write_text('raise RuntimeError()')
        with self.assertRaisesRegex(ValueError,'SOURCE_SHA_CHANGED'):self.tree().resolve('pkg.Model')
        self.assertIsNone(self.tree().module_path('../outside'))

    def test_conditional_alias_cycle_and_dynamic_factory_remain_unknown(self):
        self.put('pkg','if flag:\n from other import A as Model\nelse:\n from other import B as Model\nX=Y\nY=X\nDynamic=make_model()\n')
        tree=self.tree()
        self.assertEqual(tree.resolve('pkg.Model')['status'],'CONDITIONAL_OR_AMBIGUOUS_ALIAS')
        self.assertEqual(tree.resolve('pkg.X')['status'],'ALIAS_CYCLE_OR_DEPTH_LIMIT')
        self.assertEqual(tree.resolve('pkg.Dynamic')['status'],'DYNAMIC_OR_MISSING_SYMBOL')

    def test_discovery_does_not_activate_conditional_or_plugin_overrides(self):
        self.put('vllm.model_executor.models.registry',"_VLLM_MODELS={'Example':('example','Model'),'Missing':('absent','Model')}\n")
        self.put('vllm.model_executor.models.example','class Model: pass\n')
        self.put('vllm_ascend.models',"def register_model():\n ModelRegistry.register_model('Example','vllm_ascend.alt:Model')\n",package=True)
        self.put('vllm_ascend.alt','class Model: pass\n')
        result=discover(self.tree(),configs=[{'architectures':['Remote'],'auto_map':{'AutoModel':'foreign.Code'}}])
        row=next(x for x in result['architectures'] if x['architecture']=='Example')
        self.assertTrue(row['stages']['ascend_registered']);self.assertFalse(row['stages']['implementation_resolved'])
        self.assertIsNone(row['final_implementation']);self.assertFalse(row['stages']['fault_mappable'])
        self.assertEqual(result['remote_code'][0]['status'],'REMOTE_CODE_NOT_EXECUTED')
        self.assertFalse(result['qualification_granted'])

    def test_graph_shared_producer_tuple_outputs_and_branch_guards(self):
        self.put('pkg', '''class Projection:
 def forward(self,x): return x
class Model:
 def __init__(self):
  self.main=Projection()
  self.indexer=Projection()
 def forward(self,x):
  q,scale=dynamic_quant(x)
  if enabled:
   y=self.main(q,scale)
  z=self.indexer(q,scale)
  return y,z
''')
        result=graph(self.tree(),'pkg.Model')
        edges=[x for x in result['data_flow'] if x['variable'] in ('q','scale')]
        self.assertEqual(len(edges),4)
        self.assertEqual({tuple(x['producer_output']) for x in edges},{(0,),(1,)})
        self.assertEqual(len({x['producer'] for x in edges}),1)
        self.assertTrue(all(x['runtime_join_required'] for x in edges))
        main=next(x for x in result['calls'] if x['callee']=='self.main')
        self.assertEqual(main['conditions'],['enabled']);self.assertTrue(main['attribute_candidates'])
        self.assertFalse(result['qualification_granted'])

    def test_graph_budget_and_side_effects_are_not_executed(self):
        self.put('pkg',"raise RuntimeError('must never execute')\nclass A:\n def __init__(self): self.b=B()\nclass B: pass\n")
        result=graph(self.tree(),'pkg.A',class_budget=1)
        self.assertEqual(result['unresolved'][-1]['reason'],'GRAPH_CLASS_BUDGET')
        self.assertEqual(len(result['classes']),1)

    def test_literal_lazy_export_without_importing_or_evaluating_other_calls(self):
        self.put('pkg', '''from importlib import import_module
__all__=['Model','Draft']
def __getattr__(name):
 if name not in __all__: raise AttributeError(name)
 module='.draft' if name in ('Draft',) else '.model'
 return getattr(import_module(module,__name__),name)
''',package=True)
        self.put('pkg.model','class Model: pass\n')
        result=self.tree().resolve('pkg.Model')
        self.assertEqual(result['symbol'],'pkg.model.Model');self.assertTrue(result['lazy_exports'])
        self.assertNotEqual(self.tree().resolve('pkg.Foreign')['status'],'RESOLVED_SOURCE')
        self.put('pkg',"def __getattr__(name):\n return unsafe_execute(name)\n",package=True)
        self.assertEqual(self.tree().resolve('pkg.Model')['status'],'DYNAMIC_OR_MISSING_SYMBOL')

    def test_matching_component_is_not_role_or_device_qualification(self):
        from framework_analysis.support import predict
        catalogue={'entries':[dict(row=1,public_name='fault',internal_name='internal',component_role='norm',
                                   fidelity='mechanism',required_conditions={'reader':'actual'})]}
        registry={'images':{'stack':{'roles':{'norm':{'implementations':{'pkg.Norm':{'sha256':'abc'}}}}}}}
        g={'root':'ArbitraryModel','classes':[{'symbol':'pkg.Norm','path':'pkg.py','sha256':'abc'}]}
        result=predict(g,catalogue,registry,'stack')
        self.assertEqual(result['variants'][0]['prediction'],'COMPONENT_CANDIDATE_ROLE_AND_BOUNDARY_REVIEW_REQUIRED')
        self.assertFalse(result['qualification_granted']);self.assertEqual(len(result['rows']),41)
        g['classes'][0]['sha256']='changed'
        self.assertFalse(predict(g,catalogue,registry,'stack')['variants'][0]['matched_components'])
        self.assertEqual(predict(g,catalogue,registry,'unknown')['variants'][0]['prediction'],'FRAMEWORK_PROFILE_REQUIRED')

    def test_patch_and_factory_candidates_never_establish_activation(self):
        self.put('vllm.example','''class Base:
 def forward(self,x): return x
def make_layer():
 if mode: return Base()
 return unknown_factory()
class Model:
 def __init__(self):
  self.layer=make_layer()
  self.cached=self.layer.forward
 def forward(self,x):
  self.buffer[0]=x
  return self.cached(x)
''')
        self.put('vllm_ascend.patch','''import vllm.example as base
class Replacement: pass
if device:
 base.Base=Replacement
 setattr(base.Base, dynamic_name, replacement)
''')
        from p3_static_registry import patch_declarations
        path='vllm_ascend/patch.py'
        packets=[dict(path=path,sha256=self.files[path],declarations=patch_declarations(
            (self.root/path).read_text(),'vllm_ascend.patch'))]
        result=graph(self.tree(),'vllm.example.Model',patches=packets)
        self.assertTrue(result['factory_summaries'])
        self.assertIn('vllm.example.Base',[c['symbol'] for c in result['classes']])
        # The constructor reached through a factory is also eligible for patch inspection.
        from framework_analysis.patches import PatchIndex
        choices=PatchIndex(self.tree(),packets).candidates('vllm.example.Base')
        self.assertEqual(choices[0]['resolution']['symbol'],'vllm_ascend.patch.Replacement')
        self.assertEqual(choices[0]['conditions'],['device'])
        self.assertFalse(choices[0]['patch']['activation_proven'])
        self.assertTrue(result['unresolved_patches'])
        self.assertTrue(result['cached_callables']);self.assertTrue(result['mutation_sites'])

    def test_factory_cycles_and_parameters_are_explicit_gaps(self):
        self.put('pkg','def factory(): return again()\ndef again(): return factory()\ndef parameter(cls): return cls()\n')
        from framework_analysis.factories import returns
        self.assertIn('FACTORY_CYCLE_OR_DEPTH_LIMIT',returns(self.tree(),'pkg.factory')['unresolved'])
        result=returns(self.tree(),'pkg.parameter')
        self.assertFalse(result['candidates']);self.assertTrue(result['unresolved'])

    def test_lazy_export_shadowing_not_treated_as_importlib(self):
        self.put('pkg',"from evil import import_module\ndef __getattr__(name):\n return getattr(import_module('.model',__name__),name)\n",package=True)
        self.put('pkg.model','class Model: pass\n')
        self.assertNotEqual(self.tree().resolve('pkg.Model')['status'],'RESOLVED_SOURCE')

    def test_class_factory_nested_callback_and_local_shadow(self):
        self.put('pkg','''class Projection: pass
class Text: pass
class Model:
 language_model_cls=Text
 def __init__(self):
  self.text=self.language_model_cls()
  def layer_builder(i): return Projection()
  self.layers=make_layers(layer_builder)
 def forward(self,Projection,x): return Projection(x)
''')
        result=graph(self.tree(),'pkg.Model')
        self.assertIn('pkg.Text',[c['symbol'] for c in result['classes']])
        self.assertIn('pkg.Projection',[c['symbol'] for c in result['classes']])
        nested=next(c for c in result['calls'] if c['method'].endswith('layer_builder'))
        self.assertTrue(nested['closure_bindings_required'])
        shadow=next(c for c in result['calls'] if c['method']=='pkg.Model.forward')
        self.assertEqual(shadow['candidates'][0]['resolution']['status'],'LOCAL_VALUE_REQUIRES_BINDING')

    def test_unknown_framework_oot_interface_does_not_match_by_class_name(self):
        self.put('vllm.model_executor.custom_op','class CustomOp: pass\n')
        self.put('pkg','from vllm.model_executor.custom_op import CustomOp\nclass Norm(CustomOp): pass\n')
        from framework_analysis.patches import PatchIndex
        index=PatchIndex(self.tree())
        self.assertEqual(index.protocol['status'],'INTERFACE_REVIEW_REQUIRED')
        self.assertFalse(index.custom_candidates(self.tree().resolve('pkg.Norm')))

    def test_patch_of_imported_global_is_retained_at_callsite(self):
        self.put('vllm.layers','class Linear: pass\n')
        self.put('vllm.model','from vllm.layers import Linear\nclass Model:\n def __init__(self): self.layer=Linear()\n')
        self.put('vllm_ascend.patch','import vllm.model as model\nclass Replacement: pass\nmodel.Linear=Replacement\n')
        from p3_static_registry import patch_declarations
        path='vllm_ascend/patch.py'
        packets=[dict(path=path,sha256=self.files[path],declarations=patch_declarations(
            (self.root/path).read_text(),'vllm_ascend.patch'))]
        result=graph(self.tree(),'vllm.model.Model',patches=packets)
        self.assertIn('vllm_ascend.patch.Replacement',[c['symbol'] for c in result['classes']])
        call=next(c for c in result['calls'] if c['callee']=='Linear')
        self.assertEqual(call['patch_candidates'][0]['patch']['target'],'vllm.model.Linear')


if __name__=='__main__':unittest.main()
