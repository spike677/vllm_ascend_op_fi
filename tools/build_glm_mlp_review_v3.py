"""Dense MLP component supplement and GLM value-flow review (no device claims)."""
import copy
import hashlib
import json
from pathlib import Path
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.sources import SourceTree
from framework_analysis.profile_review import evidence
from prepare_p3_static_sources import SOURCE,LOCAL
from p3_component_specs import reference

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
OUT=DOC/'weekend-20261211'


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']
        if c['role'] in ('decoder.swiglu_output','decoder.mlp_output')]
    graphs={};trees={};extra=[]
    for image in ('026','qwen4'):
        graph=graphs[image]=json.loads((ROOT/'.codex-tmp/weekend-glm-graphs-r2'/image/'graphs/e6b10a0f5329bdeb3eb8.json').read_bytes())
        for p,h in graph['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
        trees[image]=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
        refs=[reference(image,'vllm/model_executor/models/llama.py','class LlamaMLP','self.act_fn = SiluAndMul()',
                       'x = self.act_fn(x)' if image=='026' else 'maybe_fused_act_quant(self.act_fn, x, self.down_proj)','x, _ = self.down_proj(x)'),
              reference(image,'vllm_ascend/ops/activation.py','class AscendSiluAndMul','torch_npu.npu_swiglu(x)'),
              reference(image,'vllm/model_executor/models/glm4.py','from .llama import LlamaMLP as Glm4MLP','hidden_states = self.mlp(hidden_states)','hidden_states = self.post_mlp_layernorm(hidden_states)')]
        if image=='qwen4':
            refs += [reference(image,'vllm/model_executor/layers/fusion/fused_act_quant.py','key = get_input_quant_key(linear)','if key is not None:','return act_fn(x)'),
                reference(image,'vllm/model_executor/layers/fusion/quant_activation.py','return getattr(layer, "_input_quant_key", None)'),
                reference(image,'vllm_ascend/ops/linear.py','if quant_config is None:','AscendUnquantizedLinearMethod()')]
        for suffix,boundary,producer,consumer in (
            ('swiglu','actual AscendSiluAndMul.forward_oot in dense LlamaMLP','gate_up output -> npu_swiglu result','down_proj consumes activated local intermediate'),
            ('output','dense LlamaMLP.forward returned Tensor','down_proj projected and reduced output','caller post_mlp_layernorm consumes MLP output')):
            extra.append(dict(image=image,image_digest=graph['image_digest'],component='DenseMLP.'+suffix,
                boundary=boundary,producer=producer,consumers=[consumer],returns='Tensor',
                binding='after load and custom-op patches; exact dense module and actual bound callable on all Workers',
                recovery='Private replacement output only; remove hooks, drain requests and reset affected cache state or rebuild.',
                conditions=['dense LlamaMLP, hidden_act=silu','not fused routed experts','exact caller and all value consumers must be reviewed',
                    'new-image helper: unquantized down_proj has no _input_quant_key; maybe_fused_act_quant falls back to act_fn'],
                semantics='Module output proxy. No claim of modifying an internal fused MoE activation or router.',
                source_evidence=refs,runtime_qualification=False))
    specs=base+extra
    supplement=OUT/'dense-mlp-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extra,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n')
    results=[]
    for image,graph in graphs.items():
        tree=trees[image]
        refs=[evidence(tree,s) for s in ('vllm.model_executor.models.glm4.Glm4ForCausalLM.__init__',
            'vllm.model_executor.models.glm4.Glm4DecoderLayer.__init__','vllm.model_executor.models.glm4.Glm4DecoderLayer.forward',
            'vllm.model_executor.models.llama.LlamaMLP.__init__','vllm.model_executor.models.llama.LlamaMLP.forward')]
        def call(method,callee):
            values=[c for c in graph['calls'] if c['method']==method and c['callee']==callee]
            assert len(values)==1 and not values[0]['conditions'];return values[0]
        for contract in contracts:
            activation=contract['role']=='decoder.swiglu_output'
            method='vllm.model_executor.models.'+('llama.LlamaMLP.forward' if activation else 'glm4.Glm4DecoderLayer.forward')
            producer=call(method,('self.act_fn' if image=='026' else 'maybe_fused_act_quant') if activation else 'self.mlp')
            consumer=call(method,'self.down_proj' if activation else 'self.post_mlp_layernorm')
            variable='x' if activation else 'hidden_states'
            assert any(e['producer']==producer['id'] and e['consumer']==consumer['id'] and e['variable']==variable for e in graph['data_flow'])
            spec=next(s for s in extra if s['image']==image and s['component']=='DenseMLP.'+('swiglu' if activation else 'output'))
            selected_refs=refs+spec['source_evidence']
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                producer_calls=[producer['id']],consumer_calls=[consumer['id']],
                consumer_mapping=[dict(spec_consumer=spec['consumers'][0],calls=[consumer['id']])],
                edges=[dict(kind='LEXICAL_VALUE_FLOW',producer=producer['id'],consumer=consumer['id'],variable=variable)])
            descriptions=dict(component_protocol='GLM explicitly imports and constructs dense LlamaMLP; it creates SiluAndMul and down_proj, not fused experts.',
                producer_consumer=spec['producer']+'; '+spec['consumers'][0],
                sharing='One selected output per actual dense module invocation; replacement does not mutate input, parameters or residual.',
                unique_boundary='Existing full per-layer selector is retained; actual module identity, effective callable and source must match before a role trial.',
                lifecycle_recovery=spec['recovery'])
            checks={k:dict(state='MATCHED',reason=v,evidence=selected_refs,confidence='MEDIUM') for k,v in descriptions.items()}
            if image=='qwen4':
                checks['producer_consumer']['reason'] += '; source-reviewed unquantized down_proj does not advertise an input quant key, so the fusion helper calls the actual act_fn and returns its Tensor.'
            checks['sharing'].update(storage_owners=['call-local output'],alias_policy='private output replacement; no retained parameter aliases')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='all selected dense modules, no fused-expert fallback')
            checks['lifecycle_recovery'].update(lifetime='one forward plus downstream request state',recovery_action=spec['recovery'],recovery_owner='injector and drained request-state adapter')
            review=dict(contract=contract['id'],graph_sha256=digest(graph),specifications_sha256=digest(specs),
                implementation=graph['root'],image_digest=graph['image_digest'],selection=contract['selection'],
                condition_reviews=checks,boundaries={b:copy.deepcopy(item) for b in contract['boundary_types']},source_evidence=selected_refs,
                deployment_requirement='unquantized BF16 GLM; actual helper and no consumer input quant key must be checked before arm')
            facts=compile_facts(contract,graph,specs,review)
            results.append(dict(image=image,internal_name=contract['id'],review=review,facts=facts,
                runtime_registry_join='PENDING',prediction='NOT_FROZEN'))
    (OUT/'glm-mlp-semantic-review-v3.json').write_text(json.dumps(dict(results=results,
        specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(component_specs=len(extra),compiled=len(results),frozen=False)))


if __name__=='__main__':main()
