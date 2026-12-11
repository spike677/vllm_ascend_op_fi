"""Qwen attention output, including its gate and Native residual destination."""
import copy
import hashlib
import json
import zipfile
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL
from build_glm_kv_review_v3 import DOC,OUT,BACKEND


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role']=='attention.full_attention_backend'];assert len(contracts)==3
    archive=OUT/'qwen-kv-composed-graphs-v3.zip';receipt=json.loads((OUT/'qwen-kv-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    extras=[];pending=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256'];g=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            old=next(p['review'] for p in json.loads((OUT/'qwen-kv-semantic-review-v3.json').read_bytes())['results'] if p['image']==image)
            refs=old['source_evidence'];parent='vllm_ascend.patch.worker.patch_qwen3_5.AscendQwen3NextAttention.forward'
            decoder='vllm.model_executor.models.qwen3_next.Qwen3NextDecoderLayer.forward' if image=='026' else 'vllm_ascend.patch.worker.patch_qwen3_5.AscendQwen3_5DecoderLayer.forward'
            outer='vllm.model_executor.layers.attention.attention.Attention.forward'
            for p,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
            def one(method,callee):
                cs=[c for c in g['calls'] if c['method']==method and c['callee']==callee];assert len(cs)==1;return cs[0]
            fia=one(BACKEND+'.forward_fused_infer_attention','DeviceOperator.npu_fused_infer_attention_score')
            projection=one(parent,'self.o_proj');post=one(decoder,'self.post_attention_layernorm')
            wrappers=[c for c in g['calls'] if c['method']==outer and c['callee'] in ('unified_attention_with_output','torch.ops.vllm.unified_attention_with_output')];assert len(wrappers)==2
            parent_source=(SOURCE/image/tree.resolve(parent)['path']).read_text(encoding='utf-8')
            assert 'attn_output = attn_output * gate' in parent_source and 'gate = torch.sigmoid(gate)' in parent_source
            outer_source=(SOURCE/image/tree.resolve(outer)['path']).read_text(encoding='utf-8')
            assert 'output = torch.empty(' in outer_source and 'return output.view(' in outer_source
            for c in contracts:
                native=c['kind']=='native_attention'
                recovery=('Lease the complete contiguous residual, copy same-layer/same-step FIA output into its prefix, call real add-RMSNorm once, prove no legal in-place output aliases the residual, then restore exact bytes and release Native leases.' if native else 'Remove the owned wrapper/private output after the actual consumer; never replay the writer and never write the private output back into the original base.')
                recovery+=' Drain and reset contaminated full-attention/GDN request state or rebuild.'
                consumers=(['post-attention add-RMSNorm consumes the temporarily replaced residual prefix'] if native else ['parent sigmoid-gate multiplication and o_proj consume returned attention output'])
                spec=dict(image=image,image_digest=g['image_digest'],component='QwenDense.attention_output.'+c['kind'],
                    boundary=('same-layer FIA output -> Native copy into post-attention residual -> real add-RMSNorm' if native else 'caller-owned Attention output base/view -> actual backend writer -> gated projection consumer'),
                    producer=('Actual FIA output retained with request IDs, model step and actual token rows' if native else 'Caller allocates output; backend writes a view and Attention returns the flattened original allocation'),
                    consumers=consumers,binding='complete dense decoder with layer_scale/SP disabled; exact full-attention target set, actual backend and effective callables',recovery=recovery,
                    conditions=(['row26 binds FIA source width from actual backend num_heads times head_size, cross-checks parent geometry, and binds residual width from actual post-attention norm weight; require source width at most residual width and exact live tensor layouts','one request, matching actual rows and separate source/residual storage','Native library trusted SHA/ABI and bounded lease budget'] if native else ['alias: one real natural base/view chain, writer once, returned result aliases original base','denominator proxy: fresh B1 causal TND prefill, no block table; divide last output row by 64']),
                    semantics=('FIA-prefix residual destination proxy, not natural attention-to-residual computation' if native else 'Alias reproduces loss of writeback; denominator64 is an output effect proxy, not an internal denominator replay'),source_evidence=refs,runtime_qualification=False)
                extras.append(spec);producers=[fia] if native else wrappers+[fia];consumer=post if native else projection
                item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,producer_calls=[x['id'] for x in producers],consumer_calls=[consumer['id']],consumer_mapping=[dict(spec_consumer=consumers[0],calls=[consumer['id']])],
                    edges=[dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=consumer['id'],
                        argument_mapping=({'FIA result':'same-step Native residual prefix','residual':'post_attention_layernorm second argument'} if native else {'backend output':'Attention returned base -> optional sigmoid-gate multiplication -> o_proj input'}),
                        reason=('The product deliberately substitutes the observed FIA prefix into the independently carried residual; it verifies actual rows, pointer identity and restore legality. This is an injection join, not a natural tensor-flow claim.' if native else 'Qwen consumes Attention output through its optional sigmoid gate before o_proj. Source review includes that multiplication; no direct GLM-style output-to-projection claim.'),evidence=refs) for p in producers])
                meanings=dict(component_protocol=spec['producer'],producer_consumer=consumers[0],sharing='Exact caller base/view or owner-held residual region; no unowned parameter writes, no operator replay, no restore over a legal writer.',unique_boundary='Distinct full-attention parents, same layer/request/model step and actual consumer operands. Native geometry is checked before leases.',lifecycle_recovery=recovery)
                checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
                checks['sharing'].update(storage_owners=['caller output allocation' if not native else 'current decoder residual lease'],alias_policy='private writer or bounded Native lease; preserve original ownership')
                checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='full-attention target set plus same-step reader and actual geometry')
                checks['lifecycle_recovery'].update(lifetime='one writer/consumer pair plus downstream request state',recovery_action=recovery,recovery_owner='injector or Native lease owner and all-worker reset owner')
                review=dict(contract=c['id'],graph_sha256=digest(g),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],source_evidence=refs,
                    boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},condition_reviews=checks,runtime_requirement='qwen_attention_output',coverage='Full-attention layers only; GDN explicitly excluded')
                pending.append((image,c,g,review))
    specs=base+extras;results=[]
    for image,c,g,review in pending:
        review['specifications_sha256']=digest(specs);results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),prediction='NOT_FROZEN'))
    supplement=OUT/'qwen-attention-output-component-specs-v3.json';supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base)),indent=2)+'\n')
    (OUT/'qwen-attention-output-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt='qwen-kv-composed-graphs-v3.json',specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),frozen=False)))


if __name__=='__main__':main()
