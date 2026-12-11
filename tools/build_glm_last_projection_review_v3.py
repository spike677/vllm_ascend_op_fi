"""GLM final dense projection, with explicit valid-query-row requirement."""
import copy
import hashlib
import json
import zipfile
from build_glm_kv_review_v3 import ROOT,DOC,OUT
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    c=next(c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['id']=='b3.row23.nonfinite_projection')
    mlp=json.loads((OUT/'glm-mlp-semantic-review-v3.json').read_bytes())
    archive=OUT/'glm-runner-composed-graphs-v3.zip';receipt=json.loads((OUT/'glm-runner-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    extra=[];pending=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256']
            g=json.loads(raw);tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            old=next(p for p in mlp['results'] if p['image']==image and p['internal_name']=='b3.row7.mlp_contribution_loss')['review']
            refs=old['source_evidence']+[evidence(tree,'vllm_ascend.attention.attention_v1.AscendAttentionMetadataBuilder.build')]
            for r in refs:assert hashlib.sha256((SOURCE/image/r['path']).read_bytes()).hexdigest()==r['sha256']
            producer=[x for x in g['calls'] if x['method']=='vllm.model_executor.models.llama.LlamaMLP.forward' and x['callee']=='self.down_proj']
            consumer=[x for x in g['calls'] if x['method']=='vllm.model_executor.models.glm4.Glm4DecoderLayer.forward' and x['callee']=='self.post_mlp_layernorm']
            assert len(producer)==len(consumer)==1
            spec=dict(image=image,image_digest=g['image_digest'],component='GLM.final_projection',
                boundary='last decoder LlamaMLP.down_proj first returned tensor; last actual request query row only',
                producer='unquantized row-parallel down projection returns (hidden, bias); LlamaMLP returns hidden to its GLM caller',
                consumers=['Glm4DecoderLayer.post_mlp_layernorm consumes the returned dense MLP hidden tensor'],
                returns='first tuple element replaced; bias and parameters preserved',
                binding='source-pinned last decoder projection on PP1, eager DP1/PCP1/DCP1 and one request; real frame metadata checked before replacement',
                recovery='Private output only; drain consumers, remove hook, reset contaminated full-attention request state or rebuild.',
                conditions=['actual_seq_lengths_q is one host integer equal to output rows','num_actual_tokens equals output rows','same decoder attention metadata key; one actual request ID'],
                semantics='Positive infinity in a selected output row is an effect proxy, not an internal FP16 accumulation overflow.',
                source_evidence=refs,runtime_qualification=False)
            extra.append(spec)
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                producer_calls=[producer[0]['id']],consumer_calls=[consumer[0]['id']],
                consumer_mapping=[dict(spec_consumer=spec['consumers'][0],calls=[consumer[0]['id']])],
                edges=[dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=producer[0]['id'],consumer=consumer[0]['id'],
                    argument_mapping={'down_proj.return[0]':'LlamaMLP x -> GLM hidden_states -> post_mlp_layernorm(hidden_states)'},
                    reason='The tuple is unpacked in LlamaMLP and its hidden tensor is returned unchanged to the explicit GLM normalization consumer.',evidence=refs)])
            checks=copy.deepcopy(old['condition_reviews'])
            meanings=dict(component_protocol=spec['producer'],producer_consumer=spec['consumers'][0],
                sharing='Only a private output clone is modified. The projection weight, optional bias and residual state remain untouched.',
                unique_boundary='Exactly the last decoder down_proj; actual query boundary and actual token count must both equal output row count before selecting [-1]. Padding and synthetic request tails are rejected.',
                lifecycle_recovery=spec['recovery'])
            for k,v in meanings.items():checks[k].update(reason=v,evidence=refs)
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='last actual decoder projection and same-layer attention metadata, not a shape-only last-row guess')
            checks['lifecycle_recovery']['recovery_action']=spec['recovery']
            review=dict(contract=c['id'],graph_sha256=digest(g),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],
                condition_reviews=checks,source_evidence=refs,boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},runtime_requirement='glm_last_projection')
            pending.append((image,g,review))
    specs=base+extra;results=[]
    for image,g,r in pending:
        r['specifications_sha256']=digest(specs)
        results.append(dict(image=image,internal_name=c['id'],review=r,facts=compile_facts(c,g,specs,r),prediction='NOT_FROZEN'))
    supplement=OUT/'glm-last-projection-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extra,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    (OUT/'glm-last-projection-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt='glm-runner-composed-graphs-v3.json',
        specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(compiled=len(results),frozen=False)))


if __name__=='__main__':main()
