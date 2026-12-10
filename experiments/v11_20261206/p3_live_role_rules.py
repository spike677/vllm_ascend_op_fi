"""Live-object version of the P3 table, not installed in the fixed daily wheel."""
from fault_injection.b3.model_roles import SemanticTargets, native_projection_width
from p3_role_rules import RULES


def get_path(obj, path):
    for name in path.split('.'):
        obj=getattr(obj,name,None)
        if obj is None:break
    return obj


class RuleSemanticTargets(SemanticTargets):
    def __init__(self,*args,operator_facts=None,compatibility=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.operator_facts=operator_facts or {}
        self.compatibility=compatibility

    def missing(self,role,path,reason='ATTRIBUTE_ABSENT'):
        self.exclusions.setdefault(role,[]).append(dict(site=path,reason=reason))

    def resolved(self,role,objects):
        result=[];seen=set()
        for path,obj in objects:
            if obj is None or id(obj) not in self.names:
                self.missing(role,path)
            elif id(obj) not in seen:
                result.append((self.names[id(obj)],obj));seen.add(id(obj))
        return result

    def slots(self,role,rule):
        attention=[layer.self_attn for layer in self.layers if hasattr(layer,'self_attn')]
        roots={'layers':self.layers,'last_four':self.layers[-4:],'last':self.layers[-1:],'attention':attention}[rule.roots]
        pairs=[]
        for root in roots:
            for slot in rule.slots:
                options=slot.split('|');obj=next((value for key in options if (value:=get_path(root,key)) is not None),None)
                path=self.names[id(root)]+'.'+options[0]
                if role=='decoder.swiglu_output' and obj is None:
                    mlp=getattr(root,'mlp',None)
                    try:experts=list(getattr(mlp,'experts',[]))
                    except TypeError:experts=[]
                    shared=getattr(mlp,'shared_experts',None)
                    if shared is not None:experts.append(shared)
                    if experts:
                        pairs.extend((self.names.get(id(e),path)+'.act_fn',getattr(e,'act_fn',None)) for e in experts)
                        continue
                if role=='attention.rope':
                    # Cached rotary objects may have one registered name but
                    # several real parent call sites. Preserve those sites.
                    if obj is None or id(obj) not in self.names:self.missing(role,path)
                    else:pairs.append((path,obj))
                else:pairs.append((path,obj))
        return pairs if role=='attention.rope' else self.resolved(role,pairs)

    def quant(self,role,rule):
        selected=[]
        for name,module in self.modules.items():
            scheme=getattr(getattr(module,'quant_method',None),'quant_method',None)
            observed=self.operator_facts.get(name,{}).get('quant_pairs',0)>0
            if not (type(scheme).__name__=='AscendW8A8DynamicLinearMethod' if self.compatibility else observed):continue
            filters={
                'quant':lambda: name.rsplit('.',1)[-1] in ('o_proj','out_proj','down_proj','gate_up_proj'),
                'quant_column':lambda:any(c.__name__=='ColumnParallelLinear' for c in type(module).__mro__) and not module.gather_output,
                'native_geometry':lambda:any(name.startswith(self.names[id(layer)]+'.') for layer in self.layers),
            }
            if not filters[rule.family]():continue
            if rule.family=='native_geometry':
                parents=[layer for layer in self.layers if name.startswith(self.names[id(layer)]+'.')]
                if len(parents)!=1:
                    self.missing(role,name,'B3_NATIVE_INPUT_PARENT_UNPROVEN');continue
                try:geometry=native_projection_width(module,parents[0])
                except ValueError as error:
                    self.missing(role,name,str(error));continue
                if not geometry['legal']:
                    self.exclusions.setdefault(role,[]).append(dict(site=name,reason='WHOLE_ROW_WIDTH_MISMATCH',**geometry));continue
            selected.append((name,module))
        return self.resolved(role,selected)

    def resolve(self,role):
        if role not in RULES:raise ValueError('B3_UNKNOWN_SEMANTIC_ROLE')
        rule=RULES[role]
        language=getattr(self.model,'language_model',self.model)
        selectors={
            'slots':lambda:self.slots(role,rule),
            'suffix':lambda:self.resolved(role,[('lm_head',getattr(language,'lm_head',None))]),
            'absolute':lambda:self.resolved(role,[(p,get_path(self.model,p)) for p in rule.slots]),
            'interface':lambda:self.interface(role),
            'quant':lambda:self.quant(role,rule),
            'quant_column':lambda:self.quant(role,rule),
            'native_geometry':lambda:self.quant(role,rule),
        }
        return selectors[rule.family]()

    def interface(self,role):
        if role!='sampler.exponential_noise':raise ValueError('B3_INTERFACE_PROVIDER_REQUIRED')
        sampler=getattr(self.runner,'sampler',None)
        if sampler is None:
            self.missing(role,'@runner.sampler','B3_REAL_SAMPLER_REQUIRED');return []
        return [('@runner.sampler',sampler)]
