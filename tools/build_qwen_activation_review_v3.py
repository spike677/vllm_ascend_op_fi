"""Join Qwen's four selected module-output slots to every immediate consumer."""
import copy
import hashlib
import json
import zipfile
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.function_slice import calls
from framework_analysis.graph_composition import compose
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL
from build_qwen_calibration_negatives_v3 import DOC,OUT


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role']=='decoder.generic_activation']
    assert len(contracts)==7
    archive=OUT/'qwen-dense-composed-graphs-v3.zip';receipt=json.loads((OUT/'qwen-dense-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    graphs={};extras=[];results=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256']
            g=json.loads(raw);tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            symbols=['vllm_ascend.patch.worker.patch_qwen3_5.AscendQwen3NextAttention.forward',
                     'vllm_ascend.patch.worker.patch_qwen3_5.AscendGatedDeltaNetAttention.forward']
            g=compose(g,[calls(tree,s,g['image_digest']) for s in symbols])
            dense=json.loads((OUT/'qwen-dense-semantic-review-v3.json').read_bytes())
            refs=next(r['review']['source_evidence'] for r in dense['results'] if r['image']==image)+[evidence(tree,s) for s in symbols]
            for ref in refs:g['source_files'][ref['path']]=ref['sha256']
            for p,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
            forward='vllm.model_executor.models.qwen3_next.Qwen3NextDecoderLayer.forward' if image=='026' else 'vllm_ascend.patch.worker.patch_qwen3_5.AscendQwen3_5DecoderLayer.forward'
            selected=[c for c in g['calls'] if c['method']==forward]
            def get(callee):return [c for c in selected if c['callee']==callee]
            inputs=get('self.input_layernorm');post=get('self.post_attention_layernorm');attn=get('self.self_attn')+get('self.linear_attn')
            mlp=[c for c in get('self.mlp') if 'already_sequence_parallel' not in c['keywords']]
            assert len(inputs)==2 and len(post)==len(mlp)==1 and len(attn)==2
            final=[c for c in g['calls'] if c['method']=='vllm.model_executor.models.qwen3_next.Qwen3NextModel.forward' and c['callee']=='self.norm'];assert len(final)==1
            nextnorm=next(c for c in inputs if c['arguments']==['hidden_states','residual'])
            joins=[(inputs,attn,'input Norm hidden -> selected full-attention or GDN module'),
                   (attn,post,'full-attention/GDN returned projection -> post-attention Norm'),
                   (post,mlp,'post-attention Norm hidden -> dense MLP'),
                   (mlp,[nextnorm],'MLP hidden -> next layer input Norm residual branch'),
                   (mlp,final,'last-layer MLP hidden -> final Norm residual branch')]
            producers={};consumers={};edges=[];mappings=[]
            for ps,cs,label in joins:
                producers.update({p['id']:p for p in ps});consumers.update({c['id']:c for c in cs})
                mappings.append(dict(spec_consumer=label,calls=[c['id'] for c in cs]))
                for p in ps:
                    for c in cs:
                        edges.append(dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping={'hidden_states':'numeric consumer hidden input'},
                            reason=label+'. The reviewed caller passes no output buffer to attention/GDN; it consumes the returned Tensor. With layer_scale/SP/auxiliary collection disabled, no other downstream branch consumes this value; residual is carried separately.',evidence=refs))
            spec=dict(image=image,image_digest=g['image_digest'],component='QwenDense.selected_module_outputs',
                boundary='actual input/post Norm, dense MLP and self_attn or linear_attn module forward output in every decoder layer',
                producer='First hidden Tensor from selected forward, preserving any residual tuple tail',consumers=[m['spec_consumer'] for m in mappings],returns='Tensor or hidden/residual tuple',
                binding='After load and patches; exact full dense Qwen layer set, effective callables and no auxiliary/SP/layer-scale branches',
                recovery='Private output hooks removed after drain; reset downstream full attention and GDN request state with ownership proof, or rebuild.',
                conditions=['eager BF16 dense Qwen3.8','no speculative or alternate parallel path','module output only, not internal fused GDN state'],
                semantics='Generic activation at exact selected module outputs; retains current module internal state semantics and separately resets downstream request state.',source_evidence=refs,runtime_qualification=False)
            extras.append(spec);graphs[image]=g
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,producer_calls=list(producers),consumer_calls=list(consumers),consumer_mapping=mappings,edges=edges)
            meanings=dict(component_protocol=spec['producer'],producer_consumer='All five numeric joins are explicit, including both attention branches and final-layer consumer.',
                sharing='Private replacement output; preserve original residual, weights and internal GDN state buffers.',unique_boundary='Exact selector across complete dense decoder, with effective callable/source and configuration checks.',lifecycle_recovery=spec['recovery'])
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
            checks['sharing'].update(storage_owners=['call-local replacement hidden','preserved original residual'],alias_policy='no in-place writes to original tensors')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='distinct selected module objects, actual callable and full layer coverage')
            checks['lifecycle_recovery'].update(lifetime='one module return plus downstream request state',recovery_action=spec['recovery'],recovery_owner='injector and all-worker drained reset owner')
            for c in contracts:
                review=dict(contract=c['id'],graph_sha256=digest(g),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],source_evidence=refs,
                    condition_reviews=copy.deepcopy(checks),boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},runtime_requirement='qwen_dense_decoder')
                results.append(dict(image=image,internal_name=c['id'],review=review,_contract=c,prediction='NOT_FROZEN'))
    specs=base+extras;supplement=OUT/'qwen-activation-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n')
    for r in results:
        r['review']['specifications_sha256']=digest(specs);r['facts']=compile_facts(r.pop('_contract'),graphs[r['image']],specs,r['review'])
    archive=OUT/'qwen-activation-composed-graphs-v3.zip';records={}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,g in graphs.items():
            raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();z.writestr(image+'.json',raw);records[image]=dict(sha256=hashlib.sha256(raw).hexdigest())
    receipt=OUT/'qwen-activation-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
    (OUT/'qwen-activation-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),frozen=False)))


if __name__=='__main__':main()
