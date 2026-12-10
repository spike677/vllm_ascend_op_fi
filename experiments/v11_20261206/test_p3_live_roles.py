"""Object-level parity with the old resolver using recorded inventory geometry."""
import json
import math
import os
from pathlib import Path
import types
import unittest
from fault_injection.b3.model_roles import SemanticTargets
from p3_live_role_rules import RuleSemanticTargets
from p3_role_rules import RULES


class Node:
    def __iter__(self):
        return iter([v for k,v in sorted(vars(self).items(),key=lambda kv:int(kv[0]) if kv[0].isdigit() else -1) if k.isdigit()])


class ColumnParallelLinear(Node):pass


class Weight:
    def __init__(self,shape):self.shape=shape;self.ndim=len(shape)
    def numel(self):return math.prod(self.shape)


def graph(inventory):
    nodes={}
    for m in inventory['modules']:
        bases=(ColumnParallelLinear,) if any(t.rsplit('.',1)[-1]=='ColumnParallelLinear' for t in m['mro']) else (Node,)
        obj=type(m['type'].rsplit('.',1)[-1],bases,{})()
        for k,v in m.get('geometry',{}).items():setattr(obj,k,v)
        for k,v in m.get('parameters',{}).items():
            if v is not None:setattr(obj,k,Weight(v['shape']))
        q=m.get('quantization') or {}
        if q.get('scheme'):obj.quant_method=types.SimpleNamespace(quant_method=type(q['scheme'].rsplit('.',1)[-1],(),{})())
        nodes[m['path']]=obj
    for name,obj in nodes.items():
        if name:
            parent,_,slot=name.rpartition('.');setattr(nodes[parent],slot,obj)
    return nodes[''],nodes


class LiveRoleTests(unittest.TestCase):
    def test_same_objects_and_order_for_every_recorded_qwen38_role(self):
        root=Path(os.environ.get('DCAT_P3_FACTS_ROOT',str(Path(__file__).resolve().parents[2])))
        path=root/'.codex-tmp/v2-20261209/qwen38-w05/survey-before.json'
        rows=json.loads(path.read_bytes())['ranks']
        compared=0
        for rank in rows:
            model,modules=graph(rank['model_capabilities']);runner=types.SimpleNamespace(sampler=object())
            old=SemanticTargets(model,modules,runner)
            new=RuleSemanticTargets(model,modules,runner,compatibility=True)
            facts={name:{'quant_pairs':1} for name,module in modules.items()
                if type(getattr(getattr(module,'quant_method',None),'quant_method',None)).__name__=='AscendW8A8DynamicLinearMethod'}
            discovered=RuleSemanticTargets(model,modules,runner,operator_facts=facts)
            for role in RULES:
                if role=='tp.collective_buffers':continue
                try:expected=old.resolve(role)
                except ValueError:
                    # Text-only inventory cannot demonstrate vision targets.
                    self.assertEqual(role,'vision.patch_conv3d')
                    self.assertEqual(new.resolve(role),[])
                    self.assertTrue(new.exclusions[role]);continue
                self.assertEqual(new.resolve(role),expected,(rank['rank'],role));compared+=1
                self.assertEqual(discovered.resolve(role),expected,(rank['rank'],role,'observed selection'))
        self.assertEqual(compared,32)

    def test_missing_one_layer_preserves_valid_sites(self):
        layers=[types.SimpleNamespace(mlp=object()),types.SimpleNamespace()]
        model=types.SimpleNamespace(layers=layers);modules={'':model,'layers.0':layers[0],'layers.1':layers[1],'layers.0.mlp':layers[0].mlp}
        resolver=RuleSemanticTargets(model,modules)
        self.assertEqual(resolver.resolve('decoder.mlp_output'),[('layers.0.mlp',layers[0].mlp)])
        self.assertEqual(resolver.exclusions['decoder.mlp_output'][0]['site'],'layers.1.mlp')

    def test_cached_rotary_preserves_all_parent_sites(self):
        rotary=object();parents=[types.SimpleNamespace(rotary_emb=rotary) for _ in range(2)]
        layers=[types.SimpleNamespace(self_attn=p) for p in parents];model=types.SimpleNamespace(layers=layers)
        modules={'':model,**{f'layers.{i}':layer for i,layer in enumerate(layers)},
            **{f'layers.{i}.self_attn':p for i,p in enumerate(parents)},'shared_rotary':rotary}
        result=RuleSemanticTargets(model,modules).resolve('attention.rope')
        self.assertEqual([p for p,_ in result],['layers.0.self_attn.rotary_emb','layers.1.self_attn.rotary_emb'])
        self.assertIs(result[0][1],result[1][1])

    def test_quant_discovery_does_not_fall_back_to_class_name(self):
        scheme=type('AscendW8A8DynamicLinearMethod',(),{})()
        projection=types.SimpleNamespace(quant_method=types.SimpleNamespace(quant_method=scheme))
        layer=types.SimpleNamespace(o_proj=projection);model=types.SimpleNamespace(layers=[layer])
        modules={'':model,'layers.0':layer,'layers.0.o_proj':projection}
        self.assertEqual(RuleSemanticTargets(model,modules).resolve('decoder.dynamic_quant_projection'),[])
        observed=RuleSemanticTargets(model,modules,operator_facts={'layers.0.o_proj':{'quant_pairs':1}})
        self.assertEqual(observed.resolve('decoder.dynamic_quant_projection'),[('layers.0.o_proj',projection)])


if __name__=='__main__':unittest.main()
