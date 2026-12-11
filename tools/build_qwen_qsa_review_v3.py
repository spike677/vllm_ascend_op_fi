"""Qwen4 shared DQ main/full + indexer/prefix joins, without trial promotion."""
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
from build_qwen_calibration_negatives_v3 import ROOT,DOC,OUT


def main():
    image='qwen4';tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
    role='decoder.dynamic_quant_projection'
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role']==role]
    excluded={'b3.row7.projection_input_loss':'INPUT_HANDLER_NOT_ADAPTED_TO_SHARED_PREPARED','b3.row31.requant_path':'QMM_OUTPUT_HANDLER_NOT_ADAPTED_TO_SHARED_PREPARED'}
    contracts=[c for c in contracts if c['id'] not in excluded];assert len(contracts)==6
    cfg=json.loads((ROOT/'.codex-tmp/p3-deployment-inputs-20261210/new_model/config.json').read_bytes())['text_config']
    quant=json.loads((ROOT/'.codex-tmp/p3-deployment-inputs-20261210/new_model/quant_model_description.json').read_bytes())
    expected={f'model.language_model.layers.{i}.self_attn.{p}.weight' for i,k in enumerate(cfg['layer_types']) if k=='full_attention' for p in ('q_proj','k_proj','v_proj','indexer.index_qk_proj')}
    assert {k for k,v in quant.items() if k.endswith('.weight') and v=='W8A8_DYNAMIC'}==expected
    root='vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpForConditionalGeneration'
    ns='vllm_ascend.models.qwen4_exp.qsa.';helper='vllm_ascend.models.qwen4_exp.qsa_projection_quant.'
    parent=ns+'AscendQwen4ExpQSAAttention';side=ns+'AscendQSAIndexer';transaction=ns+'_qsa_shared_dynamic_quant_with_output'
    scheme='vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.AscendW8A8DynamicLinearMethod'
    upstream='vllm.models.qwen4_exp.amd.qsa.Qwen4ExpQSAAttention'
    symbols=[parent+'.__init__',parent+'.forward',parent+'._run_qsa',parent+'._project_qkv_gate',side+'.forward',side+'.project_qk',transaction,
        helper+'prepare_qsa_dynamic_quant',helper+'qsa_dynamic_quant_prefix',helper+'can_reuse_qsa_dynamic_quant',helper+'can_fuse_qsa_separate_projection_prepare',
        scheme+'.prepare_input_for_overlap',scheme+'.apply',upstream+'.forward','vllm.model_executor.models.qwen3_next.Qwen3NextAttention._project_qkv_gate']
    refs=[evidence(tree,s) for s in symbols+[root,'vllm.models.qwen4_exp.amd.qsa_indexer.QSAIndexer.__init__','vllm_ascend.ops.linear.AscendQKVParallelLinear.forward','vllm_ascend.ops.linear.AscendReplicatedLinear.forward']]
    refs.append(evidence(tree,'vllm_ascend.patch.platform.patch_qwen4_config.Qwen4MoeConfig.from_dict'))
    g=dict(root=root,image_digest=IMAGES[image],source_files={},classes=[],calls=[],data_flow=[])
    slices={s:calls(tree,s,IMAGES[image]) for s in symbols};g=compose(g,list(slices.values()))
    for r in refs:g['source_files'][r['path']]=r['sha256']
    def one(method,callee):
        found=[c for c in slices[method]['calls'] if c['callee']==callee];assert len(found)==1,(method,callee,len(found));return found[0]
    producer=one(scheme+'.prepare_input_for_overlap','torch_npu.npu_dynamic_quant')
    ordinary=one(scheme+'.apply','torch_npu.npu_dynamic_quant');qmm=one(scheme+'.apply','torch_npu.npu_quant_matmul')
    prepare=one(transaction,'prepare_qsa_dynamic_quant');main=one(transaction,'layer.qkv_proj.quant_method.apply')
    prefix=one(side+'.forward','qsa_dynamic_quant_prefix');sidecall=one(side+'.project_qk','self.index_qk_proj.quant_method.apply')
    readers=[one(parent+'._run_qsa','self._project_qkv_gate'),one(transaction,'layer._project_qkv_gate'),one(side+'.project_qk','qk.split')]
    normalmain=one(upstream+'.forward','self.qkv_proj');normalside=one(side+'.project_qk','self.index_qk_proj')
    def edge(p,c,m,why):return dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping=m,reason=why,evidence=refs)
    edges=[edge(producer,prepare,{'quantized_x,pertoken_scale':'PreparedLinearInput'},'The main scheme prepares a single packet from contiguous BF16 hidden rows.'),
        edge(prepare,main,{'prepared':'main full-row matrix input'},'Unfused INT8 QSA invokes actual main quant_method.apply directly.'),
        edge(prepare,prefix,{'prepared_input':'same packet carried through _run_qsa to indexer'},'With PCP off, the indexer slices quantized/scales to num_actual_tokens; no second DQ.'),
        edge(prefix,sidecall,{'quantized[:rows],scale[:rows]':'indexer actual matrix input'},'The actual packet prefix remains owned by the same model-frame ledger.'),
        edge(main,qmm,{'prepared.quantized,prepared.scale':'x1,pertoken_scale'},'Main numeric reader uses its own local INT8 weight and BF16 channel scales.'),
        edge(sidecall,qmm,{'prefix.quantized,prefix.scale':'x1,pertoken_scale'},'Indexer numeric reader uses its independent replicated matrix. The ledger requires exactly one QMM per consumer.'),
        edge(ordinary,qmm,{'own DQ pair':'x1,pertoken_scale'},'Long/non-shareable fallback uses separate ordinary DQ calls; same-frame pair checks remain mandatory.'),
        edge(normalmain,ordinary,{'hidden_states':'scheme input'},'The upstream separate projection branch remains an ordinary source-bound QKV call.'),
        edge(normalside,ordinary,{'hidden_states[:actual_rows]':'scheme input'},'The separate indexer branch quantizes its own real-token prefix.')]
    edges += [edge(qmm,r,{'QMM result':'QKV gate/Norm/RoPE or indexer Q/K split'},'Both numerical output paths feed the existing QSA and indexer calculations; no model values are reconstructed.') for r in readers]
    consumer_groups=[('shared DQ preparation',[prepare]),('main full-row matrix reader',[main,qmm]),('indexer prefix matrix reader',[prefix,sidecall,qmm]),('independent DQ fallback',[ordinary]),('main and indexer output consumers',readers)]
    spec=dict(image=image,image_digest=IMAGES[image],role=role,component='QSA.shared_INT8_pair',boundary='unfused QSA qkv plus indexer.index_qk pair on each full-attention layer',producer='main prepare_input_for_overlap DQ or each separate fallback DQ',consumers=[s for s,_ in consumer_groups],returns='full main projection and real-row indexer prefix',binding='actual QSA parent aliases, no fused-indexer/PCP/LoRA/speculation; exact complete cohort',recovery='Private packet replacements only; ledger closes after both numeric readers; drain and reset main/indexer/GDN request state or rebuild, unproven recovery isolates.',conditions=['BF16 eager INT8 two-projection layout','runtime row/prefix and frame-owner checks; separate long-input fallback remains independently checked'],semantics='Six shared-input quantization variants only; no generic input-loss or output-requant claim.',source_evidence=refs,runtime_qualification=False)
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries'];specs=base+[spec]
    meanings=dict(component_protocol=spec['producer'],producer_consumer='Main full rows and indexer real-row prefix consume the same packet exactly once; ordinary fallback consumes independent packets.',sharing='SharedPreparedLedger keys owner, generation, frame and requests, validates exact tensor views and full/prefix cohort, transforms the shared pair once.',unique_boundary=spec['binding'],lifecycle_recovery=spec['recovery'])
    checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
    checks['sharing'].update(storage_owners=['call-local main packet and bounded prefix view','unchanged independent main/indexer weights'],alias_policy='one transform, both registered consumers, no original weights or hidden-state writes')
    checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='every full-attention QSA contributes exactly main and indexer objects; no partial group')
    checks['lifecycle_recovery'].update(lifetime='model frame plus downstream request state',recovery_action=spec['recovery'],recovery_owner='shared packet owner and all-worker reset owner')
    producers=[producer,prepare,prefix,main,sidecall,qmm,ordinary,normalmain,normalside]
    item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,producer_calls=[c['id'] for c in producers],consumer_calls=list(dict.fromkeys(c['id'] for _,cs in consumer_groups for c in cs)),consumer_mapping=[dict(spec_consumer=s,calls=[c['id'] for c in cs]) for s,cs in consumer_groups],edges=edges)
    results=[]
    for c in contracts:
        review=dict(contract=c['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),implementation=root,image_digest=IMAGES[image],selection=c['selection'],source_evidence=refs,condition_reviews=copy.deepcopy(checks),boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},runtime_requirement='qwen_qsa_shared_quant')
        results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),prediction='NOT_FROZEN'))
    supplement=OUT/'qwen-qsa-component-specs-v3.json';supplement.write_text(json.dumps(dict(entries=[spec],base_sha256=digest(base),qualification_granted=False),indent=2)+'\n')
    archive=OUT/'qwen-qsa-composed-graphs-v3.zip';raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode()
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr(image+'.json',raw)
    receipt=OUT/'qwen-qsa-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs={image:dict(sha256=hashlib.sha256(raw).hexdigest())}),indent=2)+'\n')
    (OUT/'qwen-qsa-semantic-review-v3.json').write_text(json.dumps(dict(results=results,excluded_variants=excluded,graph_archive=archive.name,graph_receipt=receipt.name,specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),excluded=excluded,frozen=False)))


if __name__=='__main__':main()
