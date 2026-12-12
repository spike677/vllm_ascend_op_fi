"""Bind reviewed components to live objects, without granting qualification.

The registry selects semantic roles. Existing providers still validate dynamic
arguments, actual consumers and recovery. No observer-derived role fallback.
"""
import hashlib
import inspect
from pathlib import Path
from .component_rules import REGISTRY
from .unreviewed_path import UnreviewedPath


def qualified(cls):
    return cls.__module__ + '.' + cls.__qualname__


class ComponentRegistry:
    def __init__(self, image_digest, *, model=None, runner=None, registry=REGISTRY):
        self.image_digest = image_digest
        from .component_source_repairs import supplement
        self.rules = supplement(image_digest, registry['images'].get(image_digest))
        self.input_sha256 = dict(registry['input_sha256'])
        self.hashes = {}
        self.model = model
        self.runner = runner
        self.model_checked = False

    def role(self, name, *, internal_name=None):
        if self.rules is None:
            raise UnreviewedPath('M2_SOFTWARE_STACK_ADAPTER_REQUIRED')
        value = self.rules['roles'].get(name)
        if value is None:
            raise UnreviewedPath('M2_COMPONENT_ROLE_ADAPTER_REQUIRED:' + name)
        if self.model is not None:
            model_name=qualified(type(self.model))
            declaration=self.rules.get('model_role_wiring',{}).get(model_name,{}).get(name)
            if declaration is None:
                raise UnreviewedPath('M2_ROLE_COMPOSITION_REVIEW_REQUIRED:'+name+':'+model_name)
            if declaration.get('variant_wiring') is not None and internal_name is not None:
                declaration=declaration['variant_wiring'].get(internal_name)
                if declaration is None:
                    raise UnreviewedPath('M2_VARIANT_COMPOSITION_REVIEW_REQUIRED:'+str(internal_name))
            actual=self.source(type(self.model))
            if actual not in [dict(path=r['path'],sha256=r['sha256']) for r in declaration['source_evidence']]:
                raise UnreviewedPath('M2_ROLE_MODEL_SOURCE_CHANGED:'+name)
            for requirement in declaration.get('runtime_requirements',[]):
                language=getattr(self.model,'language_model',self.model)
                decoder=getattr(language,'model',language)
                if requirement=='v4_eager_v1':
                    from .official_v4 import check
                    check(self,name)
                elif requirement=='norm_sequence_parallel_disabled':
                    layers=list(getattr(decoder,'layers',[]))
                    if not layers or any(getattr(layer,'use_sequence_parallel_moe',None) is not False for layer in layers):
                        raise UnreviewedPath('M2_NORM_SEQUENCE_PARALLEL_COMPOSITION_REQUIRED')
                elif requirement=='real_lm_head_on_this_stage':
                    head=getattr(language,'lm_head',None)
                    if head is None or type(head).__name__=='PPMissingLayer':
                        raise UnreviewedPath('M2_LM_HEAD_NOT_ON_THIS_STAGE')
                elif requirement=='glm_v1_sampling':
                    from .sampling_protocol import check
                    check(self,self.runner)
                elif requirement=='mla_local_projections':
                    from .mla_local_protocol import check
                    check(self,decoder,self.runner)
                elif requirement=='mla_module_outputs':
                    from .mla_module_protocol import check
                    check(self,decoder,self.runner)
                elif requirement=='mla_projection_weight':
                    from .mla_weight_protocol import check
                    check(self,decoder,self.runner)
                elif requirement=='mla_decoder_norm':
                    from .mla_norm_protocol import check
                    check(self,decoder,self.runner)
                elif requirement=='qwen_hc_moe_output':
                    from .qwen_hc_protocol import check
                    check(self,decoder,self.runner)
                elif requirement=='qwen_qsa_shared_quant':
                    from .qwen_qsa_protocol import check
                    check(self,decoder,self.runner)
                elif requirement=='qwen_local_projections':
                    from .qwen_local_protocol import check
                    check(self,decoder,self.runner,name)
                elif requirement=='qwen_standard_projections':
                    from .qwen_projection_protocol import check
                    check(self,decoder,self.runner,name)
                elif requirement=='qwen_full_attention_kv':
                    from .qwen_attention_protocol import check_kv
                    check_kv(self,decoder,self.runner,native=internal_name=='b3.row41.kv_tail_corruption')
                elif requirement=='qwen_visual_patch':
                    from .qwen_vision_protocol import check
                    check(self,self.model,self.runner)
                elif requirement=='qwen_attention_output':
                    from .qwen_attention_protocol import check_output
                    check_output(self,decoder,self.runner,native=internal_name=='b3.row26.attention_destination')
                elif requirement=='qwen_fused_rope':
                    from .qwen_attention_protocol import check
                    check(self,decoder,self.runner)
                elif requirement=='qwen_dense_decoder':
                    from .qwen_dense_protocol import check
                    check(self,decoder,self.runner,activation=name=='decoder.swiglu_output')
                elif requirement=='qwen_wrapped_standard_head':
                    from .head_protocol import check_wrapped
                    check_wrapped(self,language,self.runner)
                elif requirement in ('glm_standard_head','ordinary_standard_head'):
                    from .head_protocol import check
                    check(self,language,self.runner)
                elif requirement=='glm_last_projection':
                    from .last_projection_protocol import check
                    check(self,decoder,self.runner)
                elif requirement=='glm_native_vtail':
                    from .native_kv_protocol import check
                    check(self,decoder)
                elif requirement=='glm_causal_full_attention':
                    from .paged_kv_protocol import check
                    check(self,decoder)
                elif requirement in ('dense_unquantized_glm_mlp','dense_unquantized_glm_mlp_helper'):
                    from .dense_mlp_protocol import check
                    check(self,decoder,helper=requirement.endswith('_helper'))
                else:raise UnreviewedPath('M2_ROLE_RUNTIME_REQUIREMENT_UNKNOWN:'+requirement)
            value=dict(value,model_wiring=declaration)
            if declaration.get('protocols'):value['protocols']=declaration['protocols']
            self.model_checked=True
        return value

    def preflight(self, definition, pairs):
        from .composition_gate import from_protocols, patterns_for_role, ADAPTERS
        role=definition['scope'];rule=self.role(role,internal_name=definition.get('name'))
        if rule.get('model_wiring',{}).get('variant_wiring') is not None:
            raise UnreviewedPath('M2_VARIANT_COMPOSITION_REVIEW_REQUIRED:'+str(definition.get('name')))
        reviewed=rule.get('model_wiring',{}).get('reviewed_internal_names')
        if reviewed is not None and definition.get('name') not in reviewed:
            raise UnreviewedPath('M2_VARIANT_COMPOSITION_REVIEW_REQUIRED:'+str(definition.get('name')))
        if role=='tp.collective_buffers':
            if len(pairs)!=1 or pairs[0][0]!='@tp':raise UnreviewedPath('M2_TP_TARGET_CHANGED')
            from .collective_protocol import check
            check(self,self.runner,pairs[0][1])
        if 'mla_local_projections' in rule.get('model_wiring',{}).get('runtime_requirements',[]):
            from .mla_local_protocol import targets
            targets(self,definition,pairs)
        if 'qwen_hc_moe_output' in rule.get('model_wiring',{}).get('runtime_requirements',[]):
            from .qwen_hc_protocol import targets
            targets(self,definition,pairs)
        if 'qwen_qsa_shared_quant' in rule.get('model_wiring',{}).get('runtime_requirements',[]):
            from .qwen_qsa_protocol import targets
            targets(self,definition,pairs)
        if 'qwen_local_projections' in rule.get('model_wiring',{}).get('runtime_requirements',[]):
            from .qwen_local_protocol import targets
            targets(self,definition,pairs)
        if 'qwen_standard_projections' in rule.get('model_wiring',{}).get('runtime_requirements',[]):
            from .qwen_projection_protocol import targets
            targets(self,definition,pairs)
        if set(rule.get('model_wiring',{}).get('runtime_requirements',[])) & {'qwen_fused_rope','qwen_full_attention_kv','qwen_attention_output'}:
            from .qwen_attention_protocol import targets
            targets(self,definition,pairs)
        if 'qwen_visual_patch' in rule.get('model_wiring',{}).get('runtime_requirements',[]):
            from .qwen_vision_protocol import targets
            targets(self,definition,pairs)
        model_refs=[]
        if self.model is not None:model_refs=[self.source(type(self.model))]
        sharing=True
        if role=='decoder.dynamic_quant_projection':
            from .shared_prepared_runtime import groups
            names={name for name,_ in pairs}
            sharing=all(not (names & set(p['consumers'])) or set(p['consumers'])<=names for p in groups(self.model,self))
        unique=bool(pairs) and len({id(obj) for _,obj in pairs})==len(pairs)
        if role=='attention.rope':
            # Cached rotary objects may be shared. The reviewed injector pins
            # distinct attention-parent forwards, not the shared cache object.
            modules=dict(self.model.named_modules()) if self.model is not None else {}
            parents=[modules.get(path.rsplit('.',1)[0]) for path,_ in pairs]
            unique=bool(pairs) and len({id(parent) for parent in parents})==len(pairs) and all(
                parent is not None and getattr(parent,'rotary_emb',None) is obj
                for parent,(_,obj) in zip(parents,pairs))
        result=from_protocols(definition,rule,model_evidence=model_refs,
            patterns=patterns_for_role(role),adapters=ADAPTERS,sharing_proven=sharing,
            targets_unique=unique,
            model_wiring=rule.get('model_wiring'))
        result['runtime_requirements']=list(rule.get('model_wiring',{}).get('runtime_requirements',[]))
        if rule.get('model_wiring',{}).get('coverage'):result['coverage']=rule['model_wiring']['coverage']
        return result

    def selection_scope(self,role):
        rule=self.role(role)
        requirements=rule.get('model_wiring',{}).get('runtime_requirements',[])
        if role=='attention.full_attention_backend' and 'qwen_attention_output' in requirements:
            from .qwen_attention_protocol import output_selection
            return output_selection(self)
        if 'mla_local_projections' not in requirements:return None
        from .mla_local_protocol import selection
        return selection(self,role)

    def component_sites(self, role):
        if role!='decoder.dynamic_quant_projection' or self.model is None:return set()
        if not hasattr(self,'shared_projection_sites'):
            from .shared_prepared_runtime import groups
            plans=groups(self.model,self)
            modules=dict(self.model.named_modules())
            self.shared_projection_sites={id(modules[path]) for plan in plans for path in plan['consumers']}
            from .qwen_qsa_protocol import fused_sites
            self.shared_projection_sites.update(fused_sites(self.model))
        return self.shared_projection_sites

    def source(self, obj, *, expected=None):
        try:
            path = inspect.getsourcefile(obj)
            if not path:
                raise ValueError('no Python source')
            if path not in self.hashes:
                self.hashes[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            digest = self.hashes[path]
        except (TypeError, OSError, ValueError) as error:
            raise UnreviewedPath('M2_COMPONENT_SOURCE_UNREADABLE') from error
        sources = self.rules['sources'] if self.rules else {}
        matches = [relative for relative, sha in sources.items()
                   if sha == digest and Path(path).as_posix().endswith('/' + relative)]
        if not matches or (expected is not None and digest != expected):
            raise UnreviewedPath('M2_COMPONENT_IMPLEMENTATION_UNREVIEWED:' + str(path))
        return dict(path=matches[0], sha256=digest)

    def bind(self, role, obj):
        rule = self.role(role)
        name = qualified(type(obj))
        declaration = rule['implementations'].get(name)
        if declaration is None:
            raise UnreviewedPath('M2_COMPONENT_CLASS_ADAPTER_REQUIRED:' + role + ':' + name)
        source = self.source(type(obj), expected=declaration['sha256'])
        callables = {}
        # CustomOp dispatch may select forward_oot on the instance. Inspect
        # each actual selected callable; a reviewed class cannot bless a patch.
        attributes=declaration.get('callable_attributes',('forward','forward_oot','_forward_method'))
        for attr in attributes:
            method = getattr(obj, attr, None)
            if callable(method):
                function = getattr(method, '__func__', method)
                declared = inspect.getattr_static(type(obj), getattr(function, '__name__', ''), None)
                if getattr(method, '__self__', None) is not obj or declared is not function:
                    raise UnreviewedPath('M2_COMPONENT_CALLABLE_BINDING_CHANGED:' + attr)
                callables[attr] = dict(module=getattr(function, '__module__', None),
                    qualname=getattr(function, '__qualname__', None), **self.source(function))
        if not callables:
            raise UnreviewedPath('M2_COMPONENT_CALLABLE_REQUIRED')
        provider = getattr(obj, 'quant_method', None)
        selected = getattr(provider, 'quant_method', provider)
        quant = None
        if role in ('decoder.dynamic_quant_projection', 'decoder.local_column_projection',
                    'decoder.native_residual_projection'):
            if selected is None or type(selected).__name__ != 'AscendW8A8DynamicLinearMethod':
                raise UnreviewedPath('M2_QUANT_REPRESENTATION_ADAPTER_REQUIRED')
            quant = dict(type=qualified(type(selected)), **self.source(type(selected)))
            self.source(getattr(selected, 'apply'))
        return dict(registry='dcat.component-registry.v1', image_digest=self.image_digest,
            role=role, type=name, mro=[qualified(c) for c in type(obj).__mro__],
            implementation=source, callables=callables, quant_method=quant,
            protocols=[p['component'] for p in rule['protocols']],
            binding_phase=rule['binding_phase'], source_review='M1_SOURCE_RULE_BOUND',
            qualification=rule['qualification'], qualification_granted=False)
