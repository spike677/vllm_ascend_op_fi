"""Source joins for GLM full-attention output mechanisms (not Native 26)."""
import copy
import hashlib
import json
import zipfile
from build_glm_kv_review_v3 import ROOT,DOC,OUT,BACKEND
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']
               if c['id'] in ('b3.row15.alias_write_loss','b3.row28.attention_denominator_proxy')]
    assert len(contracts)==2
    archive=OUT/'glm-runner-composed-graphs-v3.zip'
    receipt=json.loads((OUT/'glm-runner-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    extra=[];pending=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256']
            graph=json.loads(raw)
            for name,h in graph['source_files'].items():assert hashlib.sha256((SOURCE/image/name).read_bytes()).hexdigest()==h
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            parent='vllm.model_executor.layers.attention.attention.'
            refs=[evidence(tree,s) for s in (
                'vllm.model_executor.models.glm4.Glm4ForCausalLM.__init__',
                'vllm.model_executor.models.glm4.Glm4Attention.__init__',
                'vllm.model_executor.models.glm4.Glm4Attention.forward',
                parent+'Attention.forward',parent+'unified_attention_with_output',
                BACKEND+'.forward',BACKEND+'.forward_impl',BACKEND+'.forward_fused_infer_attention')]
            calls=graph['calls']
            writers=[c for c in calls if c['method']==parent+'Attention.forward' and
                     c['callee'] in ('unified_attention_with_output','torch.ops.vllm.unified_attention_with_output')]
            assert len(writers)==2
            fia=[c for c in calls if c['method']==BACKEND+'.forward_fused_infer_attention' and
                 c['callee']=='DeviceOperator.npu_fused_infer_attention_score']
            assert len(fia)==1
            consumers=[c for c in calls if c['method']=='vllm.model_executor.models.glm4.Glm4Attention.forward' and c['callee']=='self.o_proj']
            assert len(consumers)==1
            # Verify the defining allocation/view/write/return syntax, rather
            # than inferring an alias from matching tensor shapes.
            source=(SOURCE/image/refs[3]['path']).read_text(encoding='utf-8')
            for text in ('output = torch.empty(', 'output = output.view(', 'return output.view(', 'self.impl.forward('):
                assert text in source,text
            spec=dict(image=image,image_digest=graph['image_digest'],component='GLM.full_attention_output',
                boundary='ordinary causal Attention.forward output allocation, backend writer and GLM o_proj reader',
                producer='FIA output written into a view of the caller-owned output buffer; direct and opaque dispatch enter the same backend',
                consumers=['Glm4Attention.o_proj consumes Attention returned output'],
                returns='Attention returns the original output allocation flattened by view',
                binding='After actual backend selection on every Worker; eager, PP1/PCP1/DCP1, no sink/window/cache sharing',
                recovery='Remove hooks and private output leases; drain readers, reset contaminated request caches or rebuild when reset cannot be proven.',
                conditions=['Alias: exactly one natural empty base and contiguous BF16 view, writer runs once and outer return aliases original base',
                            'Denominator proxy: fresh B1 TND prefill, no block table, exact causal sequence lengths; last output row divided by 64'],
                semantics='Alias reproduces lost base writeback; denominator64 is an output effect proxy, not an internal denominator replay.',
                source_evidence=refs,runtime_qualification=False)
            extra.append(spec)
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                producer_calls=[c['id'] for c in writers+fia],consumer_calls=[consumers[0]['id']],
                consumer_mapping=[dict(spec_consumer=spec['consumers'][0],calls=[consumers[0]['id']])],
                edges=[dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=c['id'],consumer=consumers[0]['id'],
                    argument_mapping={'backend.output':'Attention output view -> Glm4Attention attn_output -> o_proj input'},
                    reason='The wrapper dispatches to the backend with caller output, then returns its flattened allocation. GLM immediately passes it to o_proj. Storage identity and actual numeric consumption are still required live.',evidence=refs) for c in writers+fia])
            meanings=dict(component_protocol=spec['producer'],producer_consumer=spec['consumers'][0],
                sharing='Caller-owned temporary base/view is identified by allocation, pointer, offset and span. Alias writes a private copy and preserves the original base; denominator proxy replaces a fresh output. Neither mutates model weights.',
                unique_boundary='Every selected GLM self_attn.attn; exact backend and bound callables. Alternative direct/opaque dispatch is checked at the actual writer, not counted twice.',
                lifecycle_recovery=spec['recovery'])
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
            checks['sharing'].update(storage_owners=['caller output allocation','private per-call output'],alias_policy='one actual base/view chain; no replay or base writeback')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='actual Attention/backend objects and source-pinned writer and downstream projection')
            checks['lifecycle_recovery'].update(lifetime='one forward plus downstream request cache',recovery_action=spec['recovery'],recovery_owner='injector and drained framework cache owner')
            for c in contracts:
                review=dict(contract=c['id'],graph_sha256=digest(graph),implementation=graph['root'],image_digest=graph['image_digest'],
                    selection=c['selection'],condition_reviews=copy.deepcopy(checks),source_evidence=refs,
                    boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},runtime_requirement='glm_causal_full_attention')
                pending.append((image,c,graph,review))
    specs=base+extra;results=[]
    for image,c,graph,review in pending:
        review['specifications_sha256']=digest(specs)
        results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,graph,specs,review),prediction='NOT_FROZEN'))
    supplement=OUT/'glm-attention-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extra,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    (OUT/'glm-attention-semantic-review-v3.json').write_text(json.dumps(dict(results=results,
        specification_supplement=supplement.name,graph_archive=archive.name,graph_receipt='glm-runner-composed-graphs-v3.json',qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(compiled=len(results),variants=len(contracts),frozen=False)))


if __name__=='__main__':main()
