"""Developer review of GLM's two selected decoder Norm slots, from source.

Creates a semantic wiring input, not a frozen prediction or runtime admission.
Four Norms exist per layer; the existing contract deliberately selects two.
"""
import copy
import hashlib
import json
from pathlib import Path
from framework_analysis.composition_v3 import compile_facts, digest
from framework_analysis.sources import SourceTree
from framework_analysis.profile_review import evidence
from prepare_p3_static_sources import SOURCE, LOCAL

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
OUT=DOC/'weekend-20261211'
MODULE='vllm.model_executor.models.glm4.'


def main():
    specs=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']
               if c['role']=='decoder.input_and_post_attention_norm']
    results=[]
    for image in ('026','qwen4'):
        graph=json.loads((ROOT/'.codex-tmp/weekend-glm-graphs-r2'/image/'graphs/e6b10a0f5329bdeb3eb8.json').read_bytes())
        tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
        refs=[evidence(tree,MODULE+n) for n in ('Glm4ForCausalLM.__init__','Glm4Model.__init__',
             'Glm4DecoderLayer.__init__','Glm4DecoderLayer.forward')]
        for path,h in graph['source_files'].items():
            assert hashlib.sha256((SOURCE/image/path).read_bytes()).hexdigest()==h
        calls=[c for c in graph['calls'] if c['method']==MODULE+'Glm4DecoderLayer.forward']
        prod=[c for c in calls if c['callee'] in ('self.input_layernorm','self.post_attention_layernorm')]
        cons=[c for c in calls if c['callee'] in ('self.self_attn','self.mlp')]
        assert len(prod)==3 and len(cons)==2
        assert sorted(c['arguments'] for c in prod)==[['hidden_states'],['hidden_states','residual'],['hidden_states','residual']]
        assert any(c['callee']=='self.post_self_attn_layernorm' for c in calls)
        assert any(c['callee']=='self.post_mlp_layernorm' for c in calls)
        factory=[c for c in graph['calls'] if c['method']==MODULE+'Glm4Model.__init__'
                 and c['keywords'].get('layer_type')=='Glm4DecoderLayer' and c.get('class_arguments')]
        assert len(factory)==1 and not factory[0]['conditions']
        edges=[]
        for producer in prod:
            callee='self.self_attn' if producer['callee']=='self.input_layernorm' else 'self.mlp'
            consumer=next(c for c in cons if c['callee']==callee)
            assert any(f['producer']==producer['id'] and f['consumer']==consumer['id'] and f['variable']=='hidden_states' for f in graph['data_flow'])
            edges.append(dict(producer=producer['id'],consumer=consumer['id'],variable='hidden_states',kind='LEXICAL_VALUE_FLOW'))
        spec=next(s for s in specs if s['image']==image and s['component']=='Norm.residual_branches')
        item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
            producer_calls=[c['id'] for c in prod],consumer_calls=[c['id'] for c in cons],edges=edges,
            consumer_mapping=[dict(spec_consumer=spec['consumers'][0],calls=[c['id'] for c in cons])])
        semantic={
            'component_protocol':'RMSNorm calls are ordinary and residual-add branches of the reviewed Ascend Norm protocol; only normalized activation is replaced.',
            'producer_consumer':'Input Norm hidden output is passed to self_attn; post-attention Norm hidden output is passed to mlp. The residual branch remains separately carried and unmodified.',
            'sharing':'Selected Norm modules are separately constructed in each decoder layer. Returned faulty hidden activation is private; original residual is preserved.',
            'unique_boundary':'Select exactly input_layernorm and post_attention_layernorm in each actual decoder layer. Extra post_self_attn_layernorm and post_mlp_layernorm are excluded by this contract.',
            'lifecycle_recovery':'Private Norm output ends with its consuming forward. Removing hooks restores future calls; contaminated request caches require scheduler drain and reviewed request-state reset or a whole-instance rebuild.',
        }
        checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in semantic.items()}
        checks['sharing'].update(storage_owners=['one decoder call hidden output','separate preserved residual'],alias_policy='private hidden output; no parameter or residual writes')
        checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='exact selected slot, object, source and bound callable on every Worker')
        checks['lifecycle_recovery'].update(lifetime='call-local hidden output; request cache lasts until reset',recovery_action='remove hook; drain and reset FullAttentionSpec pool; rebuild if unsupported',recovery_owner='injector plus drained framework cache pool')
        for contract in contracts:
            review=dict(schema='dcat.v3.semantic-wiring-review.v1',contract=contract['id'],graph_sha256=digest(graph),
                specifications_sha256=digest(specs),implementation=graph['root'],image_digest=graph['image_digest'],
                selection=contract['selection'],condition_reviews=copy.deepcopy(checks),
                boundaries={b:copy.deepcopy(item) for b in contract['boundary_types']},
                source_evidence=refs,runtime_requirements=['eager','actual reviewed RMSNorm callable','all selected Workers','drained FullAttentionSpec ownership or rebuild'],
                status='SEMANTIC_JOIN_COMPILED_RUNTIME_REGISTRY_PENDING',qualification_granted=False)
            facts=compile_facts(contract,graph,specs,review)
            results.append(dict(image=image,internal_name=contract['id'],review=review,facts=facts,
                prediction='NOT_FROZEN',runtime_registry_join='PENDING',scope='2 of 4 Norm slots per layer; no claim of all-Norm coverage'))
    p=OUT/'glm-norm-semantic-review-v3.json';p.write_text(json.dumps(dict(results=results,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(path=str(p),compiled=len(results),frozen=False,qualification_granted=False)))


if __name__=='__main__':main()
