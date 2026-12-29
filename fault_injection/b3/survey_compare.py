"""Compare live targets with the exact c22 resolver, in the same Worker."""
import ast
import hashlib
from pathlib import Path
from .model_roles import SemanticTargets
from .recipes import RECIPES,recipe
from .stack import binding_observation

ORACLE_SHA='b06b2452ddc89b9174b9e16db9b0651d0a62a8816d11e687e585cd40e489d707'


def reference_class():
    path=Path(__file__).with_name('c22-resolver.txt');raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ORACLE_SHA:raise ValueError('V11_C22_REFERENCE_BYTES_CHANGED')
    tree=ast.parse(raw)
    nodes=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and
           node.name in ('native_projection_width','SemanticTargets')]
    if len(nodes)!=2:raise ValueError('V11_C22_REFERENCE_DEFINITIONS')
    scope={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope['SemanticTargets']


def compare_runtime(runtime):
    old=reference_class();rows={}
    def resolve(cls,definition):
        resolver=cls(runtime.model,runtime.modules,runtime.runner)
        try:
            pairs=([('@tp',runtime.comm_group)] if definition['kind']=='communication' and runtime.comm_group is not None else
                   resolver.resolve(definition['scope']))
            return pairs,resolver.exclusions,None
        except (ValueError,TypeError) as error:return [],resolver.exclusions,type(error).__name__+':'+str(error)
    for name in RECIPES:
        definition,digest=recipe(name)
        a,ex_a,error_a=resolve(old,definition);b,ex_b,error_b=resolve(SemanticTargets,definition)
        targets_equal=len(a)==len(b) and all(x==y and m is n and type(m) is type(n) for (x,m),(y,n) in zip(a,b))
        cache=runtime.target_cache.get(name)
        cache_equal=cache is None or (len(cache)==len(b) and all(x==y and m is n for (x,m),(y,n) in zip(cache,b)))
        actual=runtime.catalogue[name]
        rows[name]=dict(matched=targets_equal and cache_equal and ex_a==ex_b and error_a==error_b,
                        recipe_sha256=digest,parameters=definition,targets=[path for path,_ in b],
                        original_error=error_a,current_error=error_b,exclusions=ex_b,
                        catalogue_supported=actual.get('supported',False),catalogue_reason=actual.get('reason'),
                        bindings=[dict(path=path,forward=binding_observation(module,'forward'),
                                       forward_oot=binding_observation(module,'forward_oot'),
                                       active_forward=binding_observation(module,'_forward_method')) for path,module in b],
                        same_live_objects=targets_equal,qualified=False)
    return dict(status='MATCHED' if all(r['matched'] for r in rows.values()) else 'MISMATCH',
                reference_sha256=ORACLE_SHA,rank=runtime.rank,internal_recipes=len(rows),
                recipes=rows,qualification_granted=False,
                scope='same-process live paths, objects, types, parameters and binding descriptions; consumer execution still requires A2')
