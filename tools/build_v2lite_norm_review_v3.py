"""Review decoder Norm to MLA/MoE joins with sequence parallelism excluded."""
import copy
import hashlib
import json
import zipfile
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL
from build_model_runner_graphs_v3 import ROOT,OUT


def main():
    specs=json.loads((OUT.parent/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']
        if c['role']=='decoder.input_and_post_attention_norm']
    receipt=json.loads((OUT/'v2lite-model-runner-graphs-v3.json').read_bytes());archive=OUT/'v2lite-model-runner-graphs-v3.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    results=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256'];g=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            module='vllm.model_executor.models.deepseek_v2.'
            refs=[evidence(tree,module+n) for n in ('DeepseekV2ForCausalLM.__init__','DeepseekV2Model.forward',
                'DeepseekV2DecoderLayer.__init__','DeepseekV2DecoderLayer.forward','DeepseekV2MLAAttention.forward',
                'DeepseekV2MLP.forward','DeepseekV2MoE.forward')]
            assert all(g['source_files'].get(r['path'])==r['sha256'] for r in refs)
            calls=[c for c in g['calls'] if c['method']==module+'DeepseekV2DecoderLayer.forward']
            prod=[c for c in calls if c['callee'] in ('self.input_layernorm','self.post_attention_layernorm')]
            cons=[c for c in calls if (c['callee']=='self.self_attn' and c['conditions']==['not (self.use_mha)'])
                or (c['callee']=='self.mlp' and c['conditions']==['not (self.use_sequence_parallel_moe)'])]
            assert len(prod)==3 and len(cons)==2
            edges=[]
            for p in prod:
                target='self.self_attn' if p['callee']=='self.input_layernorm' else 'self.mlp'
                c=next(c for c in cons if c['callee']==target)
                assert any(f['producer']==p['id'] and f['consumer']==c['id'] and f['variable']=='hidden_states' for f in g['data_flow'])
                edges.append(dict(kind='LEXICAL_VALUE_FLOW',producer=p['id'],consumer=c['id'],variable='hidden_states'))
            spec=next(s for s in specs if s['image']==image and s['component']=='Norm.residual_branches')
            assert len(spec['consumers'])==1
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                producer_calls=[c['id'] for c in prod],consumer_calls=[c['id'] for c in cons],edges=edges,
                consumer_mapping=[dict(spec_consumer=spec['consumers'][0],calls=[c['id'] for c in cons])])
            meanings=dict(component_protocol='The decoder constructs two RMSNorm modules; plain and residual-add returns use the reviewed normalized-output protocol.',
                producer_consumer='On the explicit MLA, non-sequence-parallel branch, normalized input hidden states feed self_attn/MLA; normalized post-attention hidden states feed the dense or routed MoE MLP. Residual is carried separately.',
                sharing='Each selected decoder Norm has its own module. Replace only a private normalized-hidden output and preserve the residual tuple element and parameters.',
                unique_boundary='Exact input_layernorm and post_attention_layernorm slots in every actual decoder layer. Source, callable and no-sequence-parallel requirements are checked; MLA q/kv internal Norms are not silently included.',
                lifecycle_recovery='Drain the real request; remove output replacement and reset the MLA cache through its reviewed state owner, or rebuild if state reset is unsupported. Shape-only cache clearing is insufficient.')
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
            checks['sharing'].update(storage_owners=['private normalized hidden output','preserved residual'],alias_policy='no parameter or residual write')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='exact per-layer slots and bound callable; eager PP1/DP1, MLA and sequence parallel disabled')
            checks['lifecycle_recovery'].update(lifetime='call output plus downstream request cache',recovery_action=meanings['lifecycle_recovery'],recovery_owner='injector and MLA cache owner')
            for c in contracts:
                review=dict(contract=c['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),
                    implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],
                    source_evidence=refs,boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},condition_reviews=copy.deepcopy(checks),
                    resolved_branches=dict(use_mha=False,use_mla=True,use_sequence_parallel_moe=False,input_is_sequence_parallel=False),
                    runtime_requirement='mla_decoder_norm',qualification_granted=False)
                results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),runtime_registry_join='PENDING',prediction='NOT_FROZEN'))
    (OUT/'v2lite-norm-semantic-review-v3.json').write_text(json.dumps(dict(results=results,
        graph_archive=archive.name,graph_receipt='v2lite-model-runner-graphs-v3.json',qualification_granted=False),indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(compiled=len(results),runtime_registry_join='PENDING')))


if __name__=='__main__':main()
