"""Review V2 decoder module outputs, including whole-MoE returns, not routed expert internals."""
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
    base=json.loads((OUT.parent/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role'] in ('decoder.mlp_output','decoder.generic_activation')]
    archive=OUT/'v2lite-model-runner-graphs-v3.zip';receipt=json.loads((OUT/'v2lite-model-runner-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    results=[];extras=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256'];g=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files']);prefix='vllm.model_executor.models.deepseek_v2.'
            refs=[evidence(tree,prefix+n) for n in ('DeepseekV2ForCausalLM.__init__','DeepseekV2Model.__init__','DeepseekV2Model.forward',
                'DeepseekV2DecoderLayer.__init__','DeepseekV2DecoderLayer.forward','DeepseekV2MLP.forward','DeepseekV2MoE.forward','DeepseekV2MLAAttention.forward')]
            assert all(g['source_files'].get(r['path'])==r['sha256'] for r in refs)
            calls=[c for c in g['calls'] if c['method']==prefix+'DeepseekV2DecoderLayer.forward']
            norms=[c for c in calls if c['callee']=='self.input_layernorm']
            post=next(c for c in calls if c['callee']=='self.post_attention_layernorm')
            attn=next(c for c in calls if c['callee']=='self.self_attn' and c['conditions']==['not (self.use_mha)'])
            mlp=next(c for c in calls if c['callee']=='self.mlp' and c['conditions']==['not (self.use_sequence_parallel_moe)'])
            final=next(c for c in g['calls'] if c['method']==prefix+'DeepseekV2Model.forward' and c['callee']=='self.norm')
            assert len(norms)==2
            for role in ('decoder.mlp_output','decoder.generic_activation'):
                links=[(mlp,norms[-1],'NEXT_LAYER_INPUT_NORM'),(mlp,final,'FINAL_MODEL_NORM')]
                if role=='decoder.generic_activation':links += [(n,attn,'LEXICAL') for n in norms]+[(attn,post,'LEXICAL'),(post,mlp,'LEXICAL')]
                edges=[]
                for p,c,kind in links:
                    if kind=='LEXICAL':
                        assert any(f['producer']==p['id'] and f['consumer']==c['id'] and f['variable']=='hidden_states' for f in g['data_flow'])
                        edge=dict(kind='LEXICAL_VALUE_FLOW',producer=p['id'],consumer=c['id'],variable='hidden_states')
                    else:
                        edge=dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping={'layer.return.hidden_states':'next layer input_layernorm hidden or final model.norm hidden; residual remains separate'},
                            reason='The PP1 model loop carries each decoder return into the next layer, and the last return into final RMSNorm. BF16 excludes FP16 scaling; no sequence-parallel repartition or auxiliary hidden-state consumer is enabled.',evidence=refs)
                    edges.append(edge)
                producers=list(dict.fromkeys(p['id'] for p,c,k in links));consumers=list(dict.fromkeys(c['id'] for p,c,k in links))
                names={c['id']:c['method']+':'+c['callee'] for p,c,k in links}
                spec=dict(image=image,image_digest=g['image_digest'],component='V2.module_outputs.'+('mlp' if role=='decoder.mlp_output' else 'generic'),
                    boundary='whole dense/MoE MLP returns' if role=='decoder.mlp_output' else 'input Norm, post-attention Norm, MLA attention and whole dense/MoE MLP returns',
                    producer='Tensor or normalized-hidden/residual tuple at exact selected decoder slots',consumers=[names[c] for c in consumers],returns='private replacement of hidden only; original residual tuple tail preserved',
                    binding='After actual model and Ascend patches; verify complete layer span and bound callables before arm',
                    recovery='Remove private-output hooks, drain readers and reset downstream MLA cache through its reviewed owner or rebuild.',
                    conditions=['BF16','PP1/DP1/PCP1/DCP1','no sequence-parallel MLP','no aux hidden state consumers','dense MLA'],
                    semantics='Whole module output proxy, including routed-plus-shared MoE combined return. Does not modify internal routed expert activation or router scores.',source_evidence=refs,runtime_qualification=False)
                extras.append(spec)
                item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,producer_calls=producers,consumer_calls=consumers,edges=edges,
                    consumer_mapping=[dict(spec_consumer=names[c],calls=[c]) for c in consumers])
                meanings=dict(component_protocol='Source-defined DeepseekV2MLP, DeepseekV2MoE, MLA attention and Norm return protocols match the private-output injector; select exact declared slots.',
                    producer_consumer='Every selected output is linked to its next numeric consumer, including next-layer and final Norm. The full MoE return is observed after the expert dispatcher; no claim about expert-internal SwiGLU.',
                    sharing='Only newly returned hidden values are substituted; the original residual and parameters are preserved. No sequence repartition or auxiliary consumer branch is enabled.',
                    unique_boundary='All actual decoder layers and exact module classes/callables; require full PP1 layer span and BF16, with no ambiguous partial layer selection.',lifecycle_recovery=spec['recovery'])
                checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
                checks['sharing'].update(storage_owners=['private per-call hidden output'],alias_policy='original inputs, residual and parameter bytes unchanged')
                checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='exact per-layer source and bound callable, full layer span')
                checks['lifecycle_recovery'].update(lifetime='one forward and downstream request cache',recovery_action=spec['recovery'],recovery_owner='injector and MLA state owner')
                for c in [c for c in contracts if c['role']==role]:
                    review=dict(contract=c['id'],graph_sha256=digest(g),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],
                        source_evidence=refs,condition_reviews=copy.deepcopy(checks),boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},runtime_requirement='mla_module_outputs')
                    results.append(dict(image=image,internal_name=c['id'],review=review,_graph=g,_contract=c,prediction='NOT_FROZEN',runtime_registry_join='PENDING'))
    specs=base+extras;supplement=OUT/'v2lite-activation-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n')
    for p in results:
        p['review']['specifications_sha256']=digest(specs);p['facts']=compile_facts(p.pop('_contract'),p.pop('_graph'),specs,p['review'])
    (OUT/'v2lite-activation-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt='v2lite-model-runner-graphs-v3.json',
        specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),prediction='NOT_FROZEN')))


if __name__=='__main__':main()
