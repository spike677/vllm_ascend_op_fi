"""Dense Qwen DQ/QMM, parameter-reader and final-projection source joins."""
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
from build_qwen_calibration_negatives_v3 import ROOT,DOC,OUT


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    roles=('decoder.dynamic_quant_projection','attention.output_projection','decoder.final_mlp_output_projection.last_valid_token')
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role'] in roles]
    q=json.loads((ROOT/'.codex-tmp/p3-deployment-inputs-20261210/original/quant_model_description.json').read_bytes())
    cfg=json.loads((ROOT/'.codex-tmp/p3-deployment-inputs-20261210/original/config.json').read_bytes())['text_config']
    for i,kind in enumerate(cfg['layer_types']):
        prefix=f'model.language_model.layers.{i}.'
        for name in ('mlp.gate_proj','mlp.up_proj','mlp.down_proj', 'self_attn.o_proj' if kind=='full_attention' else 'linear_attn.out_proj'):
            assert q[prefix+name+'.weight']=='W8A8_DYNAMIC'
    archive=OUT/'qwen-activation-composed-graphs-v3.zip';receipt=json.loads((OUT/'qwen-activation-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    extras=[];graphs={};results=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256'];g=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            mlp='vllm.model_executor.models.'+('qwen2_moe.Qwen2MoeMLP' if image=='026' else 'qwen3_moe.Qwen3MoeMLP')
            attention='vllm_ascend.patch.worker.patch_qwen3_5.AscendQwen3NextAttention.forward'
            gdn='vllm_ascend.patch.worker.patch_qwen3_5.AscendGatedDeltaNetAttention.forward'
            row='vllm.model_executor.layers.linear.RowParallelLinear.forward';column='vllm.model_executor.layers.linear.ColumnParallelLinear.forward'
            scheme='vllm_ascend.quantization.methods.'+('w8a8_dynamic' if image=='026' else 'w8a8.w8a8_dynamic')+'.AscendW8A8DynamicLinearMethod'
            constructor='vllm.model_executor.models.qwen3_next.Qwen3NextAttention.__init__'
            symbols=[row,column,scheme+'.apply',scheme+'.process_weights_after_loading',constructor]
            if image=='qwen4':symbols+=['vllm.model_executor.layers.linear.apply_flattened']
            g=compose(g,[calls(tree,s,g['image_digest']) for s in symbols])
            refs=next(r['review']['source_evidence'] for r in json.loads((OUT/'qwen-activation-semantic-review-v3.json').read_bytes())['results'] if r['image']==image)
            refs += [evidence(tree,s) for s in symbols+['vllm_ascend.ops.linear.AscendRowParallelLinear.forward','vllm_ascend.ops.linear.AscendMergedColumnParallelLinear.forward','vllm_ascend.ops.linear_op._get_row_parallel_op']]
            for ref in refs:g['source_files'][ref['path']]=ref['sha256']
            for p,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
            def select(method,callee):return [c for c in g['calls'] if c['method']==method and c['callee']==callee]
            def one(method,callee):
                cs=select(method,callee);assert len(cs)==1,(image,method,callee,len(cs));return cs[0]
            dq=one(scheme+'.apply','torch_npu.npu_dynamic_quant')
            qmm=[c for c in select(scheme+'.apply','torch_npu.npu_quant_matmul') if c['arguments'][:3]==['quantized_x','layer.weight','layer.weight_scale']];assert len(qmm)==1;qmm=qmm[0]
            assert qmm['keywords']['pertoken_scale']=='pertoken_scale'
            gate=one(mlp+'.forward','self.gate_up_proj');down=one(mlp+'.forward','self.down_proj');oproj=one(attention,'self.o_proj')
            # The standard branch has neither pre-scattered input nor PCP rows.
            out=[c for c in select(gdn,'self.out_proj') if not c['keywords']];assert len(out)==1;out=out[0]
            make=one(constructor,'RowParallelLinear')
            apply=one(row,'self.quant_method.apply' if image=='026' else 'apply_flattened')
            if image=='qwen4':
                partial=one(row,'partial');assert partial['arguments']==['self.quant_method.apply','self']
            final=one('vllm.model_executor.models.qwen3_next.Qwen3NextModel.forward','self.norm')
            act=one(mlp+'.forward','self.act_fn' if image=='026' else 'maybe_fused_act_quant')
            graphs[image]=g
            def edge(p,c,m,why):return dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping=m,reason=why,evidence=refs)
            for role in roles:
                if role=='decoder.dynamic_quant_projection':
                    suffix='dynamic_quant';boundary='ordinary dense gate_up/down, full-attention o_proj and GDN out_proj scheme.apply'
                    producer='One DQ creates private INT8 values and per-token scales'
                    consumer_names=['one unchunked QMM consumes exact DQ tensor and scale','dense gate_up caller receives QMM output','dense down caller receives QMM output','full-attention o_proj caller receives QMM output','GDN out_proj caller receives QMM output']
                    ps=[dq,qmm];cs=[qmm,gate,down,oproj,out]
                    edges=[edge(dq,qmm,{'quantized_x':'x1','pertoken_scale':'pertoken_scale'},'Exact DQ output views feed one unchunked QMM; runtime retains pointer, shape, stride, row and numeric reader checks.')]
                    edges += [edge(qmm,c,{'QMM output':'standard projection result'},'With custom_op=None and ordinary TP, column or row linear returns this local result; rows undergo their standard all-reduce. The actual class, TP and candidate set are checked before arm.') for c in cs[1:]]
                    mappings=[dict(spec_consumer=s,calls=[c['id']]) for s,c in zip(consumer_names,cs)]
                elif role=='attention.output_projection':
                    suffix='weight_reader';boundary='selected full-attention o_proj parameter storage -> ordinary row-linear -> unchunked QMM'
                    producer='Loaded local INT8 weights or BF16 weight scales; companion FP32 scale belongs to restoration bundle'
                    consumer_names=['actual full-attention o_proj invocation','standard row quant_method.apply','unchunked QMM parameter reader']
                    ps=[make,oproj,apply];cs=[oproj,apply,qmm]
                    edges=[edge(make,oproj,{'constructor return':'self.o_proj'},'The full-attention parent holds the ordinary row projection. GDN out_proj is not selected by this weight contract.'),edge(oproj,apply,{'attn_output':'input_parallel'},'Actual TP local rows enter the inherited ordinary row implementation; custom parallel ops and chunked alternatives are refused.'),edge(apply,qmm,{'layer.weight':'QMM weight','layer.weight_scale':'QMM scale'},'The actual local parameter tensors are numerical QMM operands. The FP32 companion is restored but is not claimed as a second reader in this unchunked branch.')]
                    mappings=[dict(spec_consumer=s,calls=[c['id']]) for s,c in zip(consumer_names,cs)]
                else:
                    suffix='last_projection';boundary='last dense decoder MLP down_proj output, last valid token'
                    producer='Completed standard row projection output after reduction'
                    consumer_names=['final decoder hidden output reaches final Norm residual branch']
                    ps=[down];cs=[final];edges=[edge(down,final,{'down_proj return':'last MLP -> last decoder hidden -> final Norm'},'No expert_gate, layer_scale, auxiliary hidden consumer or SP branch. This is an output nonfinite proxy; the selector restricts it to the final decoder and request last valid row.')]
                    mappings=[dict(spec_consumer=consumer_names[0],calls=[final['id']])]
                spec=dict(image=image,image_digest=g['image_digest'],role=role,component='QwenProjection.'+suffix,boundary=boundary,producer=producer,consumers=consumer_names,returns='Tensor with standard linear tuple/bias contract',
                    binding='after loading and patches; full dense decoder, exact selected projection set, standard TP and W8A8 scheme, no custom_op/chunking',
                    recovery='Private call-local replacement or exact owned parameter-bundle restoration after drain; reset downstream full-attention and GDN state with proof, otherwise rebuild.',
                    conditions=['BF16 eager dense Qwen3.8','INT8 W8A8 local weights with BF16 scales','no SP/PCP/DCP/PP/DP/speculative branches','plain act_fn branch for dynamic-quant input'],
                    semantics='Exact selected component mechanism; no sparse expert or visual projection substitution.',source_evidence=refs,runtime_qualification=False)
                extras.append(spec)
                item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,producer_calls=[p['id'] for p in ps],consumer_calls=[c['id'] for c in cs],consumer_mapping=mappings,edges=edges)
                meanings=dict(component_protocol=producer,producer_consumer='; '.join(consumer_names),sharing='Distinct scheme and storage ownership; private transient operands or owner-held parameter bundle.',unique_boundary='Exact selected object set from the actual decoder; reject extras, missing sites, aliased storage and alternate execution.',lifecycle_recovery=spec['recovery'])
                checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
                checks['sharing'].update(storage_owners=['selected local parameter storage','private DQ/QMM result'],alias_policy='no unowned writes; preserve original tensors and all companion representations')
                checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='exact target set, effective scheme, real TP and parameter identities')
                checks['lifecycle_recovery'].update(lifetime='call-local tensor or owner-held weight lease; downstream request state',recovery_action=spec['recovery'],recovery_owner='injector plus all-worker drained reset owner')
                for c in [c for c in contracts if c['role']==role]:
                    review=dict(contract=c['id'],graph_sha256=digest(g),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],source_evidence=refs,condition_reviews=copy.deepcopy(checks),boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},runtime_requirement='qwen_standard_projections')
                    results.append(dict(image=image,internal_name=c['id'],review=review,_contract=c,prediction='NOT_FROZEN'))
    specs=base+extras;supplement=OUT/'qwen-projection-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n')
    for r in results:
        r['review']['specifications_sha256']=digest(specs);r['facts']=compile_facts(r.pop('_contract'),graphs[r['image']],specs,r['review'])
    archive=OUT/'qwen-projection-composed-graphs-v3.zip';records={}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,g in graphs.items():
            raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();z.writestr(image+'.json',raw);records[image]=dict(sha256=hashlib.sha256(raw).hexdigest())
    receipt=OUT/'qwen-projection-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
    (OUT/'qwen-projection-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),frozen=False)))


if __name__=='__main__':main()
