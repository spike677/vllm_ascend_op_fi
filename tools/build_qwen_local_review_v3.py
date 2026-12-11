"""Review Qwen local columns and owned Native input/DQ/restore boundaries."""
import copy
import hashlib
import json
import zipfile
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from framework_analysis.function_slice import calls
from framework_analysis.graph_composition import compose
from prepare_p3_static_sources import SOURCE,LOCAL
from build_qwen_calibration_negatives_v3 import ROOT,DOC,OUT


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    roles=('decoder.local_column_projection','decoder.native_residual_projection')
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role'] in roles]
    cfg=json.loads((ROOT/'.codex-tmp/p3-deployment-inputs-20261210/original/config.json').read_bytes())['text_config']
    quant=json.loads((ROOT/'.codex-tmp/p3-deployment-inputs-20261210/original/quant_model_description.json').read_bytes())
    for i,kind in enumerate(cfg['layer_types']):
        names=['mlp.gate_proj','mlp.up_proj']
        names+=['self_attn.'+x+'_proj' for x in ('q','k','v')] if kind=='full_attention' else ['linear_attn.in_proj_'+x for x in ('qkv','z','a','b')]
        for name in names:assert quant[f'model.language_model.layers.{i}.{name}.weight']=='W8A8_DYNAMIC'
    archive=OUT/'qwen-projection-composed-graphs-v3.zip';receipt=json.loads((OUT/'qwen-projection-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    extras=[];results=[];graphs={}
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256'];g=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            refs=copy.deepcopy(next(r['review']['source_evidence'] for r in json.loads((OUT/'qwen-projection-semantic-review-v3.json').read_bytes())['results'] if r['image']==image))
            symbols=['vllm_ascend.ops.linear.AscendQKVParallelLinear.forward','vllm_ascend.ops.linear.AscendMergedColumnParallelLinear.forward']
            symbols += ['vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn.QwenGatedDeltaNetAttention.'+m for m in ('create_qkvz_proj','create_ba_proj')]
            refs += [evidence(tree,s) for s in symbols]
            g=compose(g,[calls(tree,s,g['image_digest']) for s in symbols])
            for r in refs:g['source_files'][r['path']]=r['sha256']
            for p,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
            def select(method,callee):return [c for c in g['calls'] if c['method']==method and c['callee']==callee]
            def one(method,callee):
                found=select(method,callee);assert len(found)==1,(image,method,callee,len(found));return found[0]
            mlp='vllm.model_executor.models.'+('qwen2_moe.Qwen2MoeMLP' if image=='026' else 'qwen3_moe.Qwen3MoeMLP')+'.forward'
            attn='vllm_ascend.patch.worker.patch_qwen3_5.AscendQwen3NextAttention.forward'
            gdn='vllm_ascend.patch.worker.patch_qwen3_5.AscendGatedDeltaNetAttention.forward'
            scheme='vllm_ascend.quantization.methods.'+('w8a8_dynamic' if image=='026' else 'w8a8.w8a8_dynamic')+'.AscendW8A8DynamicLinearMethod.apply'
            layer='vllm.model_executor.models.qwen3_next.Qwen3NextDecoderLayer.forward' if image=='026' else 'vllm_ascend.patch.worker.patch_qwen3_5.AscendQwen3_5DecoderLayer.forward'
            dq=one(scheme,'torch_npu.npu_dynamic_quant')
            qm=[c for c in select(scheme,'torch_npu.npu_quant_matmul') if c['arguments'][:3]==['quantized_x','layer.weight','layer.weight_scale']];assert len(qm)==1;qm=qm[0]
            columns=[one(mlp,'self.gate_up_proj'),one(attn,'self.qkv_proj')]
            for callee in ('self.in_proj_qkvz','self.in_proj_ba'):
                matches=[c for c in select(gdn,callee) if "not (hasattr(self, 'in_proj_qkv'))" in c['conditions'] and 'not self.gqa_interleaved_layout' in c['conditions'] and (image=='026' or 'not (torch.compiler.is_compiling())' in c['conditions'])]
                assert len(matches)==1;columns+=matches
            act=one(mlp,'self.act_fn' if image=='026' else 'maybe_fused_act_quant')
            rope=one(attn,'torch.ops.vllm.triton_split_qkv_rmsnorm_mrope')
            core=one(gdn,'torch.ops.vllm.'+('qwen_gdn_attention_core' if image=='026' else 'qwen_gdn_packed_attention_core_norm_with_output'))
            norm=select(layer,'self.input_layernorm')+[one(layer,'self.post_attention_layernorm')]
            if image=='qwen4':
                assert one(gdn,'main_stream.wait_event')['arguments']==['ba_ready']
                assert one(gdn,'ba_stream.wait_event')['arguments']==['hidden_ready']
            graphs[image]=g
            def edge(p,c,m,why):return dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping=m,reason=why,evidence=refs)
            for contract in contracts:
                native=contract['role']==roles[1]
                consumers=['one DQ consumes the actual projection input','one QMM consumes the exact INT8/scales','local columns return QMM output','dense activation consumes gate/up output','fused QKV split/Norm/RoPE consumes full-attention output','GDN core consumes both projection outputs']
                mapping=[[dq],[qm],columns,[act],[rope],[core]]
                edges=[edge(dq,qm,{'DQ result':'x1 and pertoken_scale'},'Single unchunked QMM reads the produced values. Native input restores original BF16 bytes after DQ completion, before QMM consumes its independent quantized pair.')]
                edges += [edge(qm,c,{'local QMM result':'projection return'},'Source-bound ordinary column wrapper; no gather/custom_op/chunking.') for c in columns]
                edges += [edge(columns[0],act,{'gate_up output':'activation input'},'Dense MLP next consumes the result through its source-defined activation/helper.'),edge(columns[1],rope,{'qkv':'fused QKV operand'},'Dense qwen3_5_text selects the multimodal fused split/Norm/RoPE path.')]
                edges += [edge(c,core,{'projection output':'GDN core input'},'Old image splits qkvz and ba before the core; new eager image passes packed tensors after main_stream.wait_event(ba_ready). LoRA, interleaved and PCP branches are excluded.') for c in columns[2:]]
                edges += [edge(n,dq,{'same-layer Norm':'projection input'},('Native wrapper captures Norm residual, copies only same-shape distinct owned regions, observes DQ completion and restores bytes synchronously before returning; this is an injected alias, not a natural residual-to-DQ edge.' if native else 'The normalized hidden tensor enters gate_up or attention input columns; the source-bound scheme quantizes that input once.')) for n in norm]
                if image=='026':
                    zreader=one(gdn,'self.norm')
                    consumers.append('GDN gate Norm consumes the z slice')
                    mapping.append([zreader])
                    edges.append(edge(columns[2],zreader,{'z slice':'GDN normalization gate'},'Old image sends qkv to the core and z separately to gated Norm; both consumers are accounted for.'))
                recovery=('Native current-stream consumer event synchronizes; dcat_pw_restore verifies original bytes and releases each lease before Python DQ returns. Unproven recovery isolates the instance. ' if native else 'Private local QMM output replacement; original matrix is not modified. ')+ 'Drain hooks and reset downstream request KV/GDN state, or rebuild with evidence.'
                spec=dict(image=image,image_digest=g['image_digest'],role=contract['role'],component='QwenLocal.'+('native_input' if native else 'column_range'),boundary='dense gate_up, full-attention qkv and noninterleaved GDN qkvz/ba',producer='same-layer residual copied into real DQ input' if native else 'real local QMM output with last valid row limited to first K/64 accumulation',consumers=consumers,returns='Original local Tensor shape and tuple/bias wrapper',binding='after loading, exact actual TP object set, no LoRA/PCP/SP/PP/DP or custom/chunked linear branch',recovery=recovery,conditions=['BF16 eager dense Qwen3.8 with W8A8 columns','same-stream Native leases and single-request complete-row geometry' if native else 'private partial-accumulation phenomenon proxy'],semantics='Native input exchange, not changed model weights' if native else 'Accumulation-range phenomenon proxy, not hardware accumulator failure',source_evidence=refs,runtime_qualification=False)
                extras.append(spec)
                item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,producer_calls=[x['id'] for x in ([dq,qm]+columns+norm)],consumer_calls=[c['id'] for cs in mapping for c in cs],consumer_mapping=[dict(spec_consumer=s,calls=[c['id'] for c in cs]) for s,cs in zip(consumers,mapping)],edges=edges)
                meanings=dict(component_protocol=spec['producer'],producer_consumer='; '.join(consumers),sharing='No shared scheme or parameter storage; Native writes synchronize and restore before a later Python projection invocation, including the eager GDN ba/main streams.',unique_boundary=spec['binding'],lifecycle_recovery=recovery)
                checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
                checks['sharing'].update(storage_owners=['private result','same-layer owned BF16 input and residual' if native else 'unchanged source weights'],alias_policy='no unowned writes; exact source restoration before next projection')
                checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='exact candidate set; Native whole-row geometry and trusted library mandatory')
                checks['lifecycle_recovery'].update(lifetime='call and downstream request state',recovery_action=recovery,recovery_owner='Native lease owner and all-worker request reset owner')
                review=dict(contract=contract['id'],graph_sha256=digest(g),implementation=g['root'],image_digest=g['image_digest'],selection=contract['selection'],source_evidence=refs,condition_reviews=checks,boundaries={b:copy.deepcopy(item) for b in contract['boundary_types']},runtime_requirement='qwen_local_projections')
                results.append(dict(image=image,internal_name=contract['id'],review=review,_contract=contract,prediction='NOT_FROZEN'))
    specs=base+extras;supplement=OUT/'qwen-local-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n')
    for r in results:
        r['review']['specifications_sha256']=digest(specs);r['facts']=compile_facts(r.pop('_contract'),graphs[r['image']],specs,r['review'])
    archive=OUT/'qwen-local-composed-graphs-v3.zip';records={}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,g in graphs.items():
            raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();z.writestr(image+'.json',raw);records[image]=dict(sha256=hashlib.sha256(raw).hexdigest())
    receipt=OUT/'qwen-local-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
    (OUT/'qwen-local-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),frozen=False)))


if __name__=='__main__':main()
