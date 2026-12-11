"""Qwen4 completed MoE output -> delayed HC combine, without Norm equivalence."""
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
from generate_p3_framework_read_rules import IMAGES
from build_qwen_calibration_negatives_v3 import DOC,OUT


def main():
    image='qwen4';tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    c=next(c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['id']=='b3.row7.mlp_contribution_loss')
    root='vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpForConditionalGeneration'
    layer='vllm.models.qwen4_exp.amd.model.Qwen4ExpDecoderLayer.forward'
    model='vllm.models.qwen4_exp.amd.model.Qwen4ExpModel.forward'
    hc='vllm_ascend.models.qwen4_exp.hc_fused.AscendTextGatedResidual'
    kernel='vllm_ascend.ops.triton.qwen4_exp.hc'
    symbols=[layer,model,'vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpModel.forward',
        'vllm.model_executor.models.qwen3_next.Qwen3NextSparseMoeBlock.forward',
        hc+'.combine',hc+'.combine_and_mix',hc+'.mix',hc+'._can_mix_textgr_nz',
        'vllm_ascend.models.qwen4_exp.hc_fused._hc_decomposed_scope_active',
        'vllm_ascend.models.qwen4_exp.hc_fused._in_aclgraph_capture_or_warmup',
        kernel+'.combine_final',kernel+'._hc_combine_final',kernel+'._hc_combine_final_kernel',
        kernel+'._hc_combine_final_rowpair',kernel+'._hc_combine_final_rowpair_kernel']
    ss={s:calls(tree,s,IMAGES[image]) for s in symbols}
    g=compose(dict(root=root,image_digest=IMAGES[image],source_files={},classes=[],calls=[],data_flow=[]),list(ss.values()))
    refs=[evidence(tree,s) for s in symbols+[root,'vllm.models.qwen4_exp.amd.model.Qwen4ExpSparseMoeBlock']]
    refs.append(evidence(tree,'vllm_ascend.patch.platform.patch_qwen4_config.Qwen4MoeConfig.from_dict'))
    for r in refs:g['source_files'][r['path']]=r['sha256']
    producer=next(x for x in ss[layer]['calls'] if x['callee']=='self.mlp' and not x['keywords'])
    consumers=[x for x in ss[layer]['calls'] if x['callee'] in ('attn_hc.combine','attn_hc.combine_and_mix')]
    consumers += [x for x in ss[model]['calls'] if x['callee'] in ('layer.mlp_hyper_connection.combine','last_layer.mlp_hyper_connection.combine','final_mixer.combine_and_mix')]
    assert len(consumers)==5,(len(consumers),[x['callee'] for x in ss[model]['calls']])
    meanings=['next layer PLE pre-add materialization','next layer delayed combine and mix',
              'deepstack materialization','PP outgoing materialization (PP=1 excluded at runtime)','final mixer materialization']
    spec=dict(image=image,image_digest=IMAGES[image],component='Qwen4.MoE_completed_output',
        boundary='completed sparse MoE module Tensor return before delayed HC combine',
        producer='routed expert result plus optional replicated shared expert result, after TP reduction',
        consumers=meanings,returns='Tensor[tokens,hidden]',
        binding='whole non-SP decoder, eager BF16, PP/DP/PCP/DCP=1, no speculative path; exact MoE and HC callables',
        recovery='private output replacement; drain, remove dispatcher activity, reset QSA/indexer/GDN/PLE request state with ownership proof or rebuild',
        semantics='MLP contribution loss is a completed MoE output proxy; not internal SwiGLU or per-expert output corruption.',source_evidence=refs)
    specs=base+[spec]
    edges=[dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=producer['id'],consumer=x['id'],
        argument_mapping={'mlp_out':'prev_block_output/block_output'},
        reason='Decoder returns mlp_out separately; model loop preserves it until one explicit HC materialization. In eager mode combine_final reads block_output numerically; original residual and injection are not modified.',evidence=refs) for x in consumers]
    item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
        producer_calls=[producer['id']],consumer_calls=[x['id'] for x in consumers],edges=edges,
        consumer_mapping=[dict(spec_consumer=m,calls=[x['id']]) for m,x in zip(meanings,consumers)])
    reasons=dict(component_protocol=spec['producer'],producer_consumer='All five delayed materialization branches mapped; live PP=1 removes outgoing PP, text removes deepstack, PLE and final layer remain.',
        sharing='Private replacement of completed MoE output only; HC residual and injection weight tensors are kept untouched.',
        unique_boundary=spec['binding'],lifecycle_recovery=spec['recovery'])
    checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in reasons.items()}
    checks['sharing'].update(storage_owners=['private MoE output','separate HC residual and injection'],alias_policy='no shared write')
    checks['unique_boundary'].update(binding_phase='after load before arm',target_identity_rule=spec['binding'])
    checks['lifecycle_recovery'].update(lifetime='call-local output and downstream request state',recovery_action=spec['recovery'],recovery_owner='injector and all-worker reset owner')
    review=dict(contract=c['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),implementation=root,
        image_digest=IMAGES[image],selection=c['selection'],source_evidence=refs,condition_reviews=checks,
        boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},runtime_requirement='qwen_hc_moe_output')
    supplement=OUT/'qwen-hc-component-specs-v3.json';supplement.write_text(json.dumps(dict(entries=[spec],base_sha256=digest(base)),indent=2)+'\n')
    raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();archive=OUT/'qwen-hc-composed-graphs-v3.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr(image+'.json',raw)
    receipt=OUT/'qwen-hc-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs={image:dict(sha256=hashlib.sha256(raw).hexdigest())}),indent=2)+'\n')
    result=dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),prediction='NOT_FROZEN')
    (OUT/'qwen-hc-semantic-review-v3.json').write_text(json.dumps(dict(results=[result],graph_archive=archive.name,graph_receipt=receipt.name,specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=1,frozen=False)))


if __name__=='__main__':main()
