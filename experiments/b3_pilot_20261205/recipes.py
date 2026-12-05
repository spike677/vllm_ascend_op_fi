"""Fixed, versioned pilot recipes. No user-supplied tensor addresses or code."""
import hashlib
import json

RECIPES = {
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


def recipe(name):
    if name not in RECIPES:
        raise ValueError('B3_UNKNOWN_RECIPE')
    body = dict(name=name, revision=3, **RECIPES[name])
    return body, hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class SemanticTargets:
    """Resolve roles from live decoder objects; never encode layer numbers.

    Common decoder attributes cover ordinary dense and MLA model layouts.
    KV backend/layout support remains a separate provider admission check.
    Resolution alone never grants a new model's implementation qualification.
    """
    def __init__(self, model, modules=None):
        self.model = model
        self.names = {id(module): name for name, module in (modules.items() if modules is not None else model.named_modules())}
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
        if role == 'attention.output_projection':
            return self.named(getattr(a, 'o_proj', None) for a in attention)
        if role == 'attention.new_key_all_layers':
            return self.named(getattr(a, 'attn', None) for a in attention)
        if role == 'decoder.final_mlp_output_projection.last_valid_token':
            return self.named([getattr(getattr(self.layers[-1], 'mlp', None), 'down_proj', None)])
        raise ValueError('B3_UNKNOWN_SEMANTIC_ROLE')
