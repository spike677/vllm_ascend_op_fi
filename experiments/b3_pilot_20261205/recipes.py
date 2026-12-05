"""Fixed, versioned pilot recipes. No user-supplied tensor addresses or code."""
import hashlib
import json

RECIPES = {
    'b3.row18.norm_output': dict(row=18, kind='transient', transform='multiply', factor=256,
                                scope='all_text_norms_and_fused_qk'),
    'b3.row3.activation_precision': dict(row=3, kind='transient', transform='truncate',
                                       mantissa_bits=0, scope='all_text_swiglu'),
    'b3.row2.weight_requant': dict(row=2, kind='weight', transform='saturating_add',
                                 offset=96, scope='last_two_full_attention_o_proj'),
    'b3.row14.key_integer_quant.token_post': dict(row=14, kind='kv', transform='fake_quant',
        integer_bits=4, range_divisor=16, scale='token_post_rope',
        scope='last_two_full_attention_new_key', prefix_cache=False),
    'b3.row23.nonfinite_projection': dict(row=23, kind='transient', transform='positive_infinity',
        scope='last_valid_token_row_all_text_projections'),
}


def recipe(name):
    if name not in RECIPES:
        raise ValueError('B3_UNKNOWN_RECIPE')
    body = dict(name=name, revision=1, **RECIPES[name])
    return body, hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
