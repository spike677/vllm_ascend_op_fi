"""Qwen3.8 dense decoder joins, including new-image activation helper selection."""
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
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role'] in ('decoder.input_and_post_attention_norm','decoder.swiglu_output','decoder.mlp_output')]
    assert len(contracts)==5
    cfg=json.loads((ROOT/'.codex-tmp/p3-deployment-inputs-20261210/original/config.json').read_bytes())['text_config']
    assert cfg['model_type']=='qwen3_5_text' and cfg['hidden_act']=='silu' and not cfg.get('layer_scale',False)
    graphs={};slices={};references={};extras=[]
    constructor='vllm.model_executor.models.qwen3_5.Qwen3_5DecoderLayer.__init__'
    model_forward='vllm.model_executor.models.qwen3_next.Qwen3NextModel.forward'
    for image in ('026','qwen4'):
        tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
        root='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration' if image=='026' else 'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration'
        mlp='vllm.model_executor.models.'+('qwen2_moe.Qwen2MoeMLP' if image=='026' else 'qwen3_moe.Qwen3MoeMLP')
        # 0.26 defines an Ascend subclass but never installs it. The loaded
        # layer inherits Qwen3NextDecoderLayer.forward in that image.
        forward='vllm.model_executor.models.qwen3_next.Qwen3NextDecoderLayer.forward' if image=='026' else 'vllm_ascend.patch.worker.patch_qwen3_5.AscendQwen3_5DecoderLayer.forward'
        symbols=[constructor,forward,model_forward,mlp+'.__init__',mlp+'.forward','vllm_ascend.ops.activation.AscendSiluAndMul.forward_oot']
        if image=='qwen4':symbols+=['vllm.model_executor.layers.fusion.fused_act_quant.maybe_fused_act_quant','vllm.model_executor.layers.fusion.quant_activation.get_input_quant_key','vllm_ascend.patch.worker.patch_qwen3_5._qwen3_5_decoder_layer_init_with_dense_sp']
        assert tree.resolve('vllm.model_executor.models.qwen3_next.Qwen3NextMLP.forward')['symbol']==mlp+'.forward'
        ss={s:calls(tree,s,IMAGES[image]) for s in symbols}
        g=compose(dict(root=root,image_digest=IMAGES[image],source_files={},classes=[],calls=[],data_flow=[]),list(ss.values()))
        refs=[evidence(tree,s) for s in symbols+[root,'vllm.model_executor.models.qwen3_5.Qwen3_5Model','vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration.__init__']]
        for ref in refs:g['source_files'][ref['path']]=ref['sha256']
        graphs[image]=g;slices[image]=(ss,mlp,forward);references[image]=refs
        for role,suffix,boundary,producer,consumers in (
            ('decoder.swiglu_output','swiglu','actual dense act_fn forward_oot output','dense gate_up -> AscendSiluAndMul -> private activation',['dense down_proj input']),
            ('decoder.mlp_output','mlp','ordinary dense MLP returned output','dense down_proj -> MLP Tensor return',['next decoder input Norm residual branch','last layer final Norm residual branch'])):
            extras.append(dict(image=image,image_digest=IMAGES[image],role=role,component='QwenDense.'+suffix,boundary=boundary,producer=producer,consumers=consumers,returns='Tensor',
                binding='after load and patches; exact full dense decoder, no SP/auxiliary hidden consumers/layer_scale; no expert_gate; actual helper key must select plain act_fn',
                recovery='Private replacement output; drain, remove hook, reset downstream full-attention KV and GDN state under reviewed ownership or rebuild.',
                conditions=['qwen3_5_text dense decoder, silu, BF16 eager','no PP/DP/PCP/DCP or speculative/sequence-parallel branch','new-image fusion selector returns no input quant key'],
                semantics='Named output proxy; does not emulate routed experts or an internal fused activation.',source_evidence=refs,runtime_qualification=False))
    specs=base+extras;supplement=OUT/'qwen-dense-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n')
    results=[];raws={};records={}
    for image,g in graphs.items():
        ss,mlp,forward=slices[image];refs=references[image]
        def selected(method,callee):return [c for c in ss[method]['calls'] if c['callee']==callee]
        def one(method,callee):
            values=selected(method,callee);assert len(values)==1,(image,method,callee,len(values));return values[0]
        inputs=selected(forward,'self.input_layernorm');post=one(forward,'self.post_attention_layernorm')
        assert len(inputs)==2
        attention=[one(forward,'self.linear_attn'),one(forward,'self.self_attn')]
        mlp_calls=[c for c in selected(forward,'self.mlp') if 'already_sequence_parallel' not in c['keywords']]
        assert len(mlp_calls)==1;mlp_call=mlp_calls[0]
        act=one(mlp+'.forward','self.act_fn' if image=='026' else 'maybe_fused_act_quant');down=one(mlp+'.forward','self.down_proj')
        final_norm=one(model_forward,'self.norm')
        def edge(p,c,m,why):return dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping=m,reason=why,evidence=refs)
        for contract in contracts:
            role=contract['role']
            if role=='decoder.input_and_post_attention_norm':
                spec=next(s for s in base if s['image']==image and s['component']=='Norm.residual_branches')
                producers=inputs+[post];consumers=attention+[mlp_call]
                edges=[edge(p,c,{'hidden_states':'normalized hidden_states'},'Actual layer_type selects GDN or full attention; both consumers are mapped. The residual stream is returned separately.') for p in inputs for c in attention]
                edges+=[edge(post,mlp_call,{'hidden_states':'dense MLP input'},'Dense config disables the MoE SP branch; selected ordinary MLP consumes the post-attention Norm hidden output.')]
                mapping=[dict(spec_consumer=spec['consumers'][0],calls=[c['id'] for c in consumers])]
            elif role=='decoder.swiglu_output':
                spec=next(s for s in extras if s['image']==image and s['role']==role);producers=[act];consumers=[down]
                edges=[edge(act,down,{'out':'down_proj input'},'Old image calls act_fn directly. New helper calls act_fn only when its actual get_input_quant_key returns None; live guard proves this before arm.')]
                mapping=[dict(spec_consumer=spec['consumers'][0],calls=[down['id']])]
            else:
                spec=next(s for s in extras if s['image']==image and s['role']==role);producers=[mlp_call];consumers=[inputs[1],final_norm]
                # Select the residual-bearing input_norm call, regardless of call order.
                consumers[0]=next(c for c in inputs if c['arguments']==['hidden_states','residual'])
                edges=[edge(mlp_call,c,{'MLP return':'hidden_states carried by decoder loop'},'With layer_scale=False and auxiliary hidden collection disabled, Qwen3NextModel passes the completed layer result to the next layer input Norm, or final Norm for the last layer. Residual remains separate.') for c in consumers]
                mapping=[dict(spec_consumer=s,calls=[c['id']]) for s,c in zip(spec['consumers'],consumers)]
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,producer_calls=[c['id'] for c in producers],consumer_calls=[c['id'] for c in consumers],consumer_mapping=mapping,edges=edges)
            meanings=dict(component_protocol=spec['producer'],producer_consumer='; '.join(spec['consumers']),
                sharing='Per-layer dense modules; private output replacement, preserved residual and original parameter buffers.',
                unique_boundary='Exact full loaded dense decoder and source-pinned effective callables; both attention layer types are included, without selecting a sparse expert implementation.',
                lifecycle_recovery='Remove hook and drain; downstream full-attention and GDN request state must be reset with actual ownership proof, otherwise rebuild the instance.')
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
            checks['sharing'].update(storage_owners=['private returned hidden activation','separate residual'],alias_policy='no writes to original residual or weights')
            checks['unique_boundary'].update(binding_phase='after model load and patch selection',target_identity_rule='exact dense layer set, configuration branches and effective callable identities')
            checks['lifecycle_recovery'].update(lifetime='call-local output plus downstream request state',recovery_action=meanings['lifecycle_recovery'],recovery_owner='injector and all-worker request-state reset owner')
            review=dict(contract=contract['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),implementation=g['root'],image_digest=IMAGES[image],selection=contract['selection'],
                source_evidence=refs,condition_reviews=checks,boundaries={b:copy.deepcopy(item) for b in contract['boundary_types']},runtime_requirement='qwen_dense_decoder')
            results.append(dict(image=image,internal_name=contract['id'],review=review,facts=compile_facts(contract,g,specs,review),prediction='NOT_FROZEN'))
        raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();raws[image]=raw;records[image]=dict(sha256=hashlib.sha256(raw).hexdigest())
    archive=OUT/'qwen-dense-composed-graphs-v3.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,raw in raws.items():z.writestr(image+'.json',raw)
    receipt=OUT/'qwen-dense-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
    (OUT/'qwen-dense-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),frozen=False)))


if __name__=='__main__':main()
