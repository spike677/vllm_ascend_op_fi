"""First MLA scope: three reviewed roles, TP2 with EP disabled."""
import inspect
from .model_profile import stored
from .stack import source_matches

INITIAL_RECIPES=frozenset(('b3.row18.norm_output','b3.row22.position_row_swap','b3.row39.accumulation_range'))


def selected(resolver):
    return any(stored(stored(layer,'self_attn'),'kv_a_proj_with_mqa') is not None or
               stored(stored(layer,'self_attn'),'kv_a_proj') is not None for layer in resolver.layers)


def validate_recipe(runtime,resolver,name):
    if name not in INITIAL_RECIPES:raise ValueError('V11_MLA_OUTSIDE_INITIAL_THREE_RECIPE_SCOPE')
    if len(runtime.group.members)!=2:raise ValueError('V11_MLA_INITIAL_TP2_REQUIRED')
    config=stored(runtime.runner,'vllm_config');parallel=stored(config,'parallel_config')
    if stored(parallel,'enable_expert_parallel') is not False:raise ValueError('V11_MLA_EP_DISABLED_PROOF_REQUIRED')
    if stored(parallel,'prefill_context_parallel_size')!=1 or stored(parallel,'decode_context_parallel_size')!=1:
        raise ValueError('V11_MLA_CP1_REQUIRED')
    for layer in resolver.layers:
        attention=stored(layer,'self_attn')
        if attention is None or stored(attention,'indexer') is not None or stored(attention,'kv_a_proj_with_mqa') is None:
            raise ValueError('V11_MLA_LAYER_LAYOUT_UNREVIEWED')
    if runtime.model_device.type!='cpu' and not source_matches(runtime,'mla.model',inspect.getsourcefile(type(runtime.model))):
        raise ValueError('V11_MLA_MODEL_SOURCE_CHANGED')
