"""V2 ordinary dense/attention projections; shared expert fusion stays excluded."""
import copy
import hashlib
import json
import zipfile
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.function_slice import calls
from framework_analysis.graph_composition import compose
from framework_analysis.sources import SourceTree
from framework_analysis.profile_review import evidence
from prepare_p3_static_sources import SOURCE,LOCAL
from build_model_runner_graphs_v3 import ROOT,OUT


def main():
    base=json.loads((OUT.parent/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role'] in ('decoder.swiglu_output','decoder.dynamic_quant_projection','decoder.local_column_projection')]
    assert len(contracts)==10
    cfg=json.loads((ROOT/'.codex-tmp/v2lite-prediction-20261211/config.json').read_bytes())
    quant=json.loads((ROOT/'.codex-tmp/v2lite-prediction-20261211/quant_model_description.json').read_bytes())
    assert cfg['q_lora_rank'] is None and cfg['first_k_dense_replace']==1 and cfg['n_shared_experts']==2
    for layer in range(cfg['num_hidden_layers']):
        for name in ('o_proj','q_proj'):assert quant[f'model.layers.{layer}.self_attn.{name}.weight']=='W8A8_DYNAMIC'
    for name in ('gate_proj','up_proj','down_proj'):assert quant['model.layers.0.mlp.'+name+'.weight']=='W8A8_DYNAMIC'
    archive=OUT/'v2lite-weight-composed-graphs-v3.zip';receipt=json.loads((OUT/'v2lite-weight-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    graphs={};allrefs={};extras=[];slice_by_image={}
    for image in ('026','qwen4'):
        with zipfile.ZipFile(archive) as z:raw=z.read(image+'.json')
        assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256'];g=json.loads(raw)
        t=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
        mlp='vllm.model_executor.models.deepseek_v2.DeepseekV2MLP'
        backend='vllm_ascend.attention.mla_v1.AscendMLAImpl'
        linear='vllm.model_executor.layers.linear.'
        scheme='vllm_ascend.quantization.methods.'+('w8a8_dynamic' if image=='026' else 'w8a8.w8a8_dynamic')+'.AscendW8A8DynamicLinearMethod'
        symbols=[mlp+'.__init__',mlp+'.forward',backend+'._q_proj_and_k_up_proj',backend+'.forward',linear+'ColumnParallelLinear.forward',linear+'RowParallelLinear.forward',scheme+'.apply',
                 'vllm.model_executor.models.deepseek_v2.DeepseekV2MoE.__init__','vllm_ascend.ops.activation.AscendSiluAndMul.forward_oot']
        if image=='026':symbols += ['vllm_ascend.ops.fused_moe.fused_moe.AscendMoERunner._forward_shared_experts']
        else:symbols += ['vllm_ascend.ops.fused_moe.shared_experts.AscendSharedExperts._select_mlp_path']
        slices={s:calls(t,s,g['image_digest']) for s in symbols};g=compose(g,list(slices.values()))
        refs=[evidence(t,s) for s in symbols+['vllm.model_executor.models.deepseek_v2.DeepseekV2ForCausalLM.__init__']]
        for r in refs:g['source_files'][r['path']]=r['sha256']
        for p,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
        graphs[image]=g;allrefs[image]=refs;slice_by_image[image]=(slices,mlp,backend,linear,scheme)
        for role,component,boundary,producer,consumers in (
            ('decoder.swiglu_output','MLA.dense_swiglu','actual dense-layer act_fn output','dense gate_up -> AscendSiluAndMul -> private activated Tensor',['dense down_proj input']),
            ('decoder.dynamic_quant_projection','MLA.ordinary_dynamic_quant','selected ordinary linear scheme.apply DQ/QMM pair','one DQ from dense MLP or actual MLA o_proj input',['one unchunked QMM consumes exact INT8 and scale views','numeric caller consumes QMM output']),
            ('decoder.local_column_projection','MLA.local_column_qmm','local q_proj and dense gate_up QMM output','actual local INT8 matrix and scales',['q_proj result reaches Q transform','dense gate_up result reaches SwiGLU'])):
            extras.append(dict(image=image,image_digest=g['image_digest'],component=component,role=role,boundary=boundary,producer=producer,consumers=consumers,returns='Tensor with source-defined tuple wrapper',
                binding='after load/patches; exact model object aliases, callable sources, actual TP, per-component selection',
                recovery='Private call-local operands/results; original weights unchanged; drain and remove owner hook, then reset downstream request state or rebuild.',
                conditions=['BF16 eager dense MLA, no sequence/context/pipeline/data parallel branch','ordinary non-custom TP linear, INT8 W8A8, unchunked','shared/routed experts excluded explicitly; never claim their internal activation or DQ was intercepted'],
                semantics='Limited component coverage: dense MLP and attention projections only; shared expert executor can bypass Python linears.',source_evidence=refs,runtime_qualification=False))
    specs=base+extras;supplement=OUT/'mla-local-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n')
    results=[];raws={};records={}
    for image,g in graphs.items():
        slices,mlp,backend,linear,scheme=slice_by_image[image];refs=allrefs[image]
        def one(method,callee):
            selected=[c for c in slices[method]['calls'] if c['callee']==callee]
            assert len(selected)==1,(image,method,callee,len(selected));return selected[0]
        act=one(mlp+'.forward','self.act_fn');gate=one(mlp+'.forward','self.gate_up_proj');down=one(mlp+'.forward','self.down_proj')
        qproj=one(backend+'._q_proj_and_k_up_proj','self.q_proj');oproj=one(backend+'.forward','self.o_proj')
        dq=one(scheme+'.apply','torch_npu.npu_dynamic_quant')
        qmm=[c for c in slices[scheme+'.apply']['calls'] if c['callee']=='torch_npu.npu_quant_matmul' and c['arguments'][:3]==['quantized_x','layer.weight','layer.weight_scale']]
        assert len(qmm)==1;qmm=qmm[0];assert qmm['keywords']['pertoken_scale']=='pertoken_scale'
        def edge(p,c,m,reason):return dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping=m,reason=reason,evidence=refs)
        for c in contracts:
            role=c['role'];spec=next(s for s in extras if s['image']==image and s['role']==role)
            if role=='decoder.swiglu_output':
                producers=[act];consumers=[down];edges=[edge(act,down,{'x':'activated Tensor'},'DeepseekV2MLP.forward assigns x from self.act_fn then passes it once to self.down_proj. Only ordinary dense layers are selected.')]
                mappings=[dict(spec_consumer=spec['consumers'][0],calls=[down['id']])]
            elif role=='decoder.dynamic_quant_projection':
                producers=[dq,qmm];consumers=[qmm,gate,down,oproj]
                edges=[edge(dq,qmm,{'quantized_x':'x1','pertoken_scale':'pertoken_scale'},'Exact DQ result and scale views feed the one unchunked QMM. The live provider validates pointer/shape/stride and refuses missing or extra consumers.'),
                       *[edge(qmm,caller,{'output':'original projection call result'},'The ordinary source-bound linear wrapper returns the QMM result. New-image apply_flattened binds the same quant_method through partial; no custom_op/overlap shared-expert path is selected.') for caller in (gate,down,oproj)]]
                mappings=[dict(spec_consumer=spec['consumers'][0],calls=[qmm['id']]),dict(spec_consumer=spec['consumers'][1],calls=[gate['id'],down['id'],oproj['id']])]
            else:
                producers=[qmm,gate];consumers=[qproj,gate,act]
                edges=[edge(qmm,qproj,{'output':'q_proj Tensor'},'Actual MLA impl.q_proj is the same module as the model q_proj; local column output is reshaped into Q before attention.'),edge(qmm,gate,{'output':'gate_up Tensor'},'Dense MLP uses ordinary local merged-column output without gather.'),edge(gate,act,{'gate_up':'activation input'},'Dense gate/up output is consumed by the next actual act_fn call.')]
                mappings=[dict(spec_consumer=spec['consumers'][0],calls=[qproj['id']]),dict(spec_consumer=spec['consumers'][1],calls=[gate['id'],act['id']])]
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,producer_calls=[x['id'] for x in producers],consumer_calls=[x['id'] for x in consumers],consumer_mapping=mappings,edges=edges)
            reasons=dict(component_protocol=spec['producer'],producer_consumer='; '.join(spec['consumers']),sharing='Only private operands/results; distinct live scheme instances and parameter storage. Shared expert components are excluded before binding because their executor may bypass these Python boundaries.',unique_boundary='Select only proved dense MLP and MLA q/o projections. Exact candidate set is rechecked at preflight; all excluded shared components are reported individually.',lifecycle_recovery=spec['recovery'])
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in reasons.items()}
            checks['sharing'].update(storage_owners=['call-local operands and outputs'],alias_policy='no original buffer mutation; shared/routed expert internals excluded')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='actual ordinary object aliases and exact per-component subset')
            checks['lifecycle_recovery'].update(lifetime='call plus downstream request state',recovery_action=spec['recovery'],recovery_owner='all-worker control and request-state owner')
            review=dict(contract=c['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],source_evidence=refs,
                condition_reviews=checks,boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},runtime_requirement='mla_local_projections',coverage='DENSE_MLP_AND_ATTENTION_ONLY_SHARED_AND_ROUTED_EXPERTS_EXCLUDED',qualification_granted=False)
            results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),prediction='NOT_FROZEN',qualification_granted=False))
        raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();raws[image]=raw;records[image]=dict(sha256=hashlib.sha256(raw).hexdigest())
    archive=OUT/'v2lite-local-composed-graphs-v3.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,raw in raws.items():z.writestr(image+'.json',raw)
    receipt=OUT/'v2lite-local-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
    (OUT/'v2lite-local-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),frozen=False)))

if __name__=='__main__':main()
