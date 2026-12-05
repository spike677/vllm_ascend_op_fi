"""Fixed, versioned pilot recipes. No user-supplied tensor addresses or code."""
import hashlib
import json
from .catalogue import LIBRARY
from .generic import RECIPES as GENERIC

PILOT_HISTORY = {
    'b3.row18.norm_output': dict(row=18, kind='transient', transform='multiply', factor=256,
                                scope='decoder.input_and_post_attention_norm'),
    'b3.row18.norm_output_tail_comparison': dict(row=18, kind='transient', transform='multiply', factor=256,
        scope='decoder.input_and_post_attention_norm.last_four_comparison', comparison_only=True),
    'b3.row3.activation_precision': dict(row=3, kind='transient', transform='truncate',
                                       mantissa_bits=0, scope='decoder.swiglu_output'),
    'b3.row2.weight_requant': dict(row=2, kind='weight', transform='saturating_add',
                                 offset=96, scope='attention.output_projection', snapshot_cap_bytes=1 << 30),
    'b3.row14.key_integer_quant.token_post': dict(row=14, kind='kv', transform='fake_quant',
        integer_bits=4, range_divisor=16, scale='token_post_rope',
        scope='attention.new_key_all_layers', prefix_cache=False),
    'b3.row23.nonfinite_projection': dict(row=23, kind='transient', transform='positive_infinity',
        scope='decoder.final_mlp_output_projection.last_valid_token'),
}

RECIPES = dict(LIBRARY)
for _name, _recipe in GENERIC.items():
    _target = _recipe.target
    RECIPES[_name] = dict(row=0, kind={'weight': 'weight', 'activation': 'transient',
        'kv': 'kv', 'logits': 'logits'}[_target], handler='generic', generic_target=_target,
        scope={'weight': 'attention.output_projection', 'activation': 'decoder.generic_activation',
               'kv': 'attention.new_key_all_layers', 'logits': 'decoder.logits'}[_target],
        sharding={'weight': 'row_sharded', 'activation': 'replicated', 'kv': 'kv_head',
                  'logits': 'vocabulary'}[_target], snapshot_cap_bytes=1 << 30,
        generic_recipe_sha256=_recipe.sha256)


def recipe(name):
    if name not in RECIPES:
        raise ValueError('B3_UNKNOWN_RECIPE')
    body = dict(name=name, revision=4, **RECIPES[name])
    return body, hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def native_projection_width(module,layer):
    norm=getattr(layer,'input_layernorm',None);weight=getattr(norm,'weight',None)
    width=getattr(module,'input_size_per_partition',None)
    if weight is None or weight.ndim!=1 or type(width) is not int or width<1:
        raise ValueError('B3_NATIVE_INPUT_LOCAL_WIDTH_UNPROVEN')
    source_width=weight.numel()
    return dict(legal=width==source_width,input_width=width,residual_width=source_width)


class SemanticTargets:
    """Resolve roles from live decoder objects; never encode layer numbers.

    Common decoder attributes cover ordinary dense and MLA model layouts.
    KV backend/layout support remains a separate provider admission check.
    Resolution alone never grants a new model's implementation qualification.
    """
    def __init__(self, model, modules=None, runner=None):
        self.model = model
        self.runner = runner
        self.modules = modules if modules is not None else dict(model.named_modules())
        self.names = {id(module): name for name, module in self.modules.items()}
        self.exclusions = {}
        language = getattr(model, 'language_model', model)
        decoder = getattr(language, 'model', language)
        self.layers = list(getattr(decoder, 'layers', []))
        if not self.layers:
            raise ValueError('B3_DECODER_ADAPTER_REQUIRED')

    def named(self, modules):
        result, seen = [], set()
        for module in modules:
            if module is None or id(module) not in self.names:
                raise ValueError('B3_SEMANTIC_ROLE_UNRESOLVED')
            if id(module) not in seen:
                result.append((self.names[id(module)], module))
                seen.add(id(module))
        return result

    def resolve(self, role):
        if role=='sampler.exponential_noise':
            sampler=getattr(self.runner,'sampler',None)
            if sampler is None:raise ValueError('B3_REAL_SAMPLER_REQUIRED')
            return [('@runner.sampler',sampler)]
        if role == 'decoder.mlp_output':
            return self.named(getattr(layer, 'mlp', None) for layer in self.layers)
        if role == 'decoder.generic_activation':
            modules = []
            for layer in self.layers:
                modules.extend([getattr(layer, slot, None) for slot in
                                ('input_layernorm', 'post_attention_layernorm', 'mlp')])
                modules.append(getattr(layer, 'self_attn', None) or getattr(layer, 'linear_attn', None))
            return self.named(modules)
        if role in ('decoder.lm_head', 'decoder.logits'):
            language = getattr(self.model, 'language_model', self.model)
            return self.named([getattr(language, 'lm_head', None)])
        if role in ('decoder.dynamic_quant_projection','decoder.local_column_projection','decoder.native_residual_projection'):
            selected = []
            for _, module in self.modules.items():
                scheme = getattr(getattr(module, 'quant_method', None), 'quant_method', None)
                name = self.names.get(id(module), '')
                selected_role = (name.rsplit('.', 1)[-1] in ('o_proj', 'out_proj', 'down_proj', 'gate_up_proj')
                    if role=='decoder.dynamic_quant_projection' else
                    any(c.__name__=='ColumnParallelLinear' for c in type(module).__mro__) and not module.gather_output)
                if role=='decoder.native_residual_projection':
                    selected_role=any(name.startswith(self.names[id(layer)]+'.') for layer in self.layers)
                if type(scheme).__name__ == 'AscendW8A8DynamicLinearMethod' and selected_role:
                    if role=='decoder.native_residual_projection':
                        parents=[layer for layer in self.layers if name.startswith(self.names[id(layer)]+'.')]
                        if len(parents)!=1:raise ValueError('B3_NATIVE_INPUT_PARENT_UNPROVEN')
                        geometry=native_projection_width(module,parents[0])
                        if not geometry['legal']:
                            self.exclusions.setdefault(role,[]).append(dict(site=name,reason='WHOLE_ROW_WIDTH_MISMATCH',**geometry))
                            continue
                    selected.append(module)
            return self.named(selected)
        if role in ('decoder.input_and_post_attention_norm', 'decoder.input_and_post_attention_norm.last_four_comparison'):
            layers = self.layers[-4:] if role.endswith('last_four_comparison') else self.layers
            return self.named(getattr(layer, slot, None) for layer in layers
                              for slot in ('input_layernorm', 'post_attention_layernorm'))
        if role == 'decoder.swiglu_output':
            selected = []
            for layer in self.layers:
                mlp = getattr(layer, 'mlp', None)
                if hasattr(mlp, 'act_fn'):
                    selected.append(mlp.act_fn)
                else:
                    experts = list(getattr(mlp, 'experts', []))
                    shared = getattr(mlp, 'shared_experts', None)
                    if shared is not None:
                        experts.append(shared)
                    if not experts:
                        raise ValueError('B3_MOE_ACTIVATION_ADAPTER_REQUIRED')
                    selected.extend(getattr(e, 'act_fn', None) for e in experts)
            return self.named(selected)
        attention = [layer.self_attn for layer in self.layers if hasattr(layer, 'self_attn')]
        if role == 'attention.rope':
            # vLLM may cache one rotary module for many attention parents. The
            # fused kernel runs in each parent, without calling rotary.forward.
            # Preserve those call sites instead of deduplicating by cache object.
            result=[]
            for parent in attention:
                rotary=getattr(parent,'rotary_emb',None)
                if rotary is None or id(parent) not in self.names or id(rotary) not in self.names:
                    raise ValueError('B3_SEMANTIC_ROLE_UNRESOLVED')
                result.append((self.names[id(parent)]+'.rotary_emb',rotary))
            return result
        if role == 'attention.full_attention_backend':
            return self.named(getattr(a, 'attn', None) for a in attention)
        if role == 'vision.patch_conv3d':
            vision = getattr(self.model, 'visual', None)
            embed = getattr(vision, 'patch_embed', None)
            return self.named([getattr(embed, 'proj', None)])
        if role == 'attention.output_projection':
            return self.named(getattr(a, 'o_proj', None) for a in attention)
        if role == 'attention.new_key_all_layers':
            return self.named(getattr(a, 'attn', None) for a in attention)
        if role == 'decoder.final_mlp_output_projection.last_valid_token':
            return self.named([getattr(getattr(self.layers[-1], 'mlp', None), 'down_proj', None)])
        raise ValueError('B3_UNKNOWN_SEMANTIC_ROLE')
