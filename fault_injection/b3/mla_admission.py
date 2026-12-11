"""MLA detection is descriptive; admission belongs to each component adapter."""
from .model_profile import stored


def selected(resolver):
    return any(stored(stored(layer,'self_attn'),'kv_a_proj_with_mqa') is not None or
               stored(stored(layer,'self_attn'),'kv_a_proj') is not None for layer in resolver.layers)


def validate_recipe(runtime,resolver,name):
    """Compatibility entry: no model-wide recipe, TP, EP, CP or indexer gate.

    Runtime resolves source-bound roles and calls the relevant attention,
    rotary, projection or cache provider. A description is not admission.
    """
    from .recipes import RECIPES
    definition=RECIPES[name]
    return dict(mla_detected=selected(resolver),component_role=definition['scope'],
                component_validation_required=True,qualification_granted=False)
