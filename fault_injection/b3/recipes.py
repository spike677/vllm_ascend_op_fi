"""Fixed, versioned pilot recipes. No user-supplied tensor addresses or code."""
import hashlib
import os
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


if os.environ.get('DCAT_QWEN4_STATE_TRIAL')=='single-request-v1':
    from .q4_state import TRIALS
    from .q4_qsa import TRIALS as QSA_TRIALS
    from .q4_router import TRIALS as ROUTER_TRIALS
    RECIPES.update(ROUTER_TRIALS)
    RECIPES.update(TRIALS)
    RECIPES.update(QSA_TRIALS)


def recipe(name):
    if name not in RECIPES:
        raise ValueError('B3_UNKNOWN_RECIPE')
    body = dict(name=name, revision=4, **RECIPES[name])
    return body, hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


from .model_roles import SemanticTargets, native_projection_width
