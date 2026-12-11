"""Review every selected GLM module-output consumer; no device claims."""
import copy
import hashlib
import json
from pathlib import Path
from framework_analysis.composition_v3 import compile_facts, digest
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE, LOCAL

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
OUT=DOC/'weekend-20261211'
MODULE='vllm.model_executor.models.glm4.'


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']
               if c['role']=='decoder.generic_activation']
    extras=[]; results=[]
    for image in ('026','qwen4'):
        graph=json.loads((ROOT/'.codex-tmp/weekend-glm-graphs-r2'/image/'graphs/e6b10a0f5329bdeb3eb8.json').read_bytes())
        for name,h in graph['source_files'].items():
            assert hashlib.sha256((SOURCE/image/name).read_bytes()).hexdigest()==h
        tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
        refs=[evidence(tree,s) for s in [MODULE+n for n in (
            'Glm4ForCausalLM.__init__','Glm4Model.__init__','Glm4DecoderLayer.__init__',
            'Glm4DecoderLayer.forward','Glm4Attention.forward')]+[
            'vllm.model_executor.models.llama.LlamaMLP.forward',
            'vllm_ascend.ops.layernorm.AscendRMSNorm.forward_oot']]
        links={
            'self.input_layernorm':'self.self_attn',
            'self.post_attention_layernorm':'self.mlp',
            'self.self_attn':'self.post_self_attn_layernorm',
            'self.mlp':'self.post_mlp_layernorm',
        }
        calls=[c for c in graph['calls'] if c['method']==MODULE+'Glm4DecoderLayer.forward']
        producers=[c for c in calls if c['callee'] in links]
        assert len(producers)==5  # Two input-Norm residual branches.
        consumers=[]; edges=[]; mappings=[]
        for origin,target in links.items():
            found=[c for c in calls if c['callee']==target];assert len(found)==1
            consumer=found[0];consumers.append(consumer['id'])
            for producer in [c for c in producers if c['callee']==origin]:
                edge=dict(producer=producer['id'],consumer=consumer['id'],variable='hidden_states',kind='LEXICAL_VALUE_FLOW')
                assert any(all(f[k]==edge[k] for k in ('producer','consumer','variable')) for f in graph['data_flow'])
                edges.append(edge)
            mappings.append(dict(spec_consumer=origin+' hidden output -> '+target,calls=[consumer['id']]))
        spec=dict(image=image,image_digest=graph['image_digest'],component='GLM.selected_module_outputs',
            boundary='forward returns of input_layernorm, post_attention_layernorm, self_attn and mlp in every decoder layer',
            producer='Actual normalized hidden, attention projected output and dense MLP output; first tuple element only',
            consumers=[m['spec_consumer'] for m in mappings],returns='Tensor or (hidden, residual); residual remains unchanged',
            binding='After model construction and Ascend custom-op dispatch; exact source and bound callable on every Worker',
            recovery='Remove private-output replacement hooks, drain requests and reset owned full-attention caches; rebuild if reset cannot be proven.',
            conditions=['Text GLM decoder with exact four selected module slots','eager; no unreviewed instance wrappers'],
            semantics='Generic activation primitive at named module outputs; not an internal normalization or expert primitive.',
            source_evidence=refs,runtime_qualification=False)
        extras.append(spec)
        item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
            producer_calls=[c['id'] for c in producers],consumer_calls=consumers,
            consumer_mapping=mappings,edges=edges)
        meanings=dict(component_protocol='Exact GLM modules return Tensor or hidden/residual tuple; existing transient hook replaces only hidden.',
            producer_consumer='Each of the four selected outputs has its immediate numeric consumer explicitly mapped; the two input-Norm branches converge on self_attn.',
            sharing='Private replacement output, no parameter or residual write. Shared temporary use is confined to this forward.',
            unique_boundary='Select every layer and exactly input_layernorm, post_attention_layernorm, mlp and self_attn. Post-self-attention and post-MLP norms are consumers, not additional targets.',
            lifecycle_recovery=spec['recovery'])
        checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
        checks['sharing'].update(storage_owners=['call-local replacement hidden'],alias_policy='original tensors and residual tuple tail preserved')
        checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='exact source class, actual callable and distinct selected module objects')
        checks['lifecycle_recovery'].update(lifetime='one forward plus downstream request cache',recovery_action=spec['recovery'],recovery_owner='injector and drained framework cache owner')
        results.extend(dict(image=image,internal_name=c['id'],_graph=graph,_contract=c,
            review=dict(contract=c['id'],graph_sha256=digest(graph),implementation=graph['root'],image_digest=graph['image_digest'],
                selection=c['selection'],condition_reviews=copy.deepcopy(checks),
                boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},source_evidence=refs),
            prediction='NOT_FROZEN',runtime_registry_join='PENDING') for c in contracts)
    specs=base+extras
    supplement=OUT/'glm-activation-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    for p in results:
        p['review']['specifications_sha256']=digest(specs)
        p['facts']=compile_facts(p.pop('_contract'),p.pop('_graph'),specs,p['review'])
    (OUT/'glm-activation-semantic-review-v3.json').write_text(json.dumps(dict(results=results,
        specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(compiled=len(results),variants=len(contracts),frozen=False)))


if __name__=='__main__':main()
