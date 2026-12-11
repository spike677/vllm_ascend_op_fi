"""Compile reviewed call chains separately for each semantic role.

Unknown chains stay local to their role. A source hash or a model class name
alone cannot establish producer/consumer or restoration semantics.
"""
import ast
import hashlib
from framework_analysis.sources import SourceTree
from framework_analysis.profile_review import evidence
from prepare_p3_static_sources import SOURCE,LOCAL
import json

CONDITIONS=('component_protocol','producer_consumer','sharing','unique_boundary','lifecycle_recovery')
V2='vllm.model_executor.models.deepseek_v2.DeepseekV2ForCausalLM'
NORMS=('decoder.input_and_post_attention_norm','decoder.input_and_post_attention_norm.last_four_comparison')
HEADS=('decoder.lm_head','decoder.logits')


def reviewed(refs,basis,requirements=()):
    return dict(conditions={k:dict(state='MATCHED',evidence=refs,basis=basis) for k in CONDITIONS},
                runtime_requirements=list(requirements),source_evidence=refs)


def compile_wiring(image,roles,model_types,wiring_rows):
    result={}
    # Preserve the existing, explicitly reviewed M1 model wiring, but key its
    # proof by role. No whole-model allow/deny result is used by the runtime.
    refs=list({(r['path'],r['sha256']):dict(path=r['path'],sha256=r['sha256'])
               for row in wiring_rows if row['image']==image for r in row['sources']}.values())
    for model in model_types:
        result[model]={role:reviewed(refs,'Existing M1 source-reviewed architecture wiring and component protocol') for role in roles}
    tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
    module='vllm.model_executor.models.deepseek_v2.'
    symbols=[module+s for s in ('DeepseekV2DecoderLayer.__init__','DeepseekV2DecoderLayer.forward',
        'DeepseekV2ForCausalLM.__init__','DeepseekV2ForCausalLM.compute_logits')]
    refs=[evidence(tree,s) for s in symbols]
    calls={s:{ast.unparse(n.func) for n in ast.walk(tree.node(tree.resolve(s))) if isinstance(n,ast.Call)} for s in symbols}
    assert {'self.input_layernorm','self.post_attention_layernorm','self.self_attn','self.mlp'}<=calls[symbols[1]]
    assert 'self.logits_processor' in calls[symbols[3]]
    node=tree.node(tree.resolve(symbols[3]))
    assert any(isinstance(n,ast.Call) and ast.unparse(n.func)=='self.logits_processor'
               and [ast.unparse(a) for a in n.args]==['self.lm_head','hidden_states'] for n in ast.walk(node))
    declarations={}
    for role in NORMS:
        declarations[role]=reviewed(refs[:2],
            'Decoder input Norm feeds attention; post-attention add-Norm feeds MLP. Ordinary/residual outputs are call-local; existing Norm adapter preserves return structure.',
            ['norm_sequence_parallel_disabled'])
    for role in HEADS:
        declarations[role]=reviewed(refs[2:],
            'compute_logits passes actual lm_head and hidden_states to LogitsProcessor; output reaches sampling. Weight mutation uses existing snapshot/reader/restore protocol; logits are call-local.',
            ['real_lm_head_on_this_stage'])
    result[V2]=declarations
    source={r['path']:r['sha256'] for r in refs}
    from v3_reviewed_wiring import augment
    source.update(augment(image,roles,result))
    return result,source
