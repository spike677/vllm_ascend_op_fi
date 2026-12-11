"""Source-proven exclusions for corrected identities; unreviewed rows stay separate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
from framework_analysis.composition_v3 import compile_prediction,digest
from framework_analysis.function_slice import calls
from framework_analysis.graph_composition import compose
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'


def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def decision(c,model,image):
    role=c['role'];kind=c['kind']
    if role=='vision.patch_conv3d':
        if model=='glm51':
            return 'ABSENT','The official text architecture has no visual patch convolution.','GlmMoeDsaForCausalLM inherits the text decoder and LM head; the selected configuration has no vision tower.'
        return 'INCOMPATIBLE','V4.1 patch embedding is Linear, not the required Conv3d.','DeepseekV41PatchEmbed flattens spatial RGB patches and applies nn.Linear. vision.validate requires a five-dimensional weight with kernel (2,16,16); a Linear substitute would change the named mechanism.'
    if kind in ('kv','native_kv','alias','attention','native_attention'):
        return 'ADAPTER_MISSING','Current ordinary full-attention providers cannot bind this cache/backend.','The selected architecture uses '+('sparse MLA plus an indexer' if model=='glm51' else 'V4.1 SWA and compressed/shared cache owners')+'; the current providers require AscendAttentionBackendImpl and its ordinary paged-K ownership. A state reset implementation alone is not a numeric fault adapter.'
    if c['id']=='b3.row23.nonfinite_projection':
        return 'ADAPTER_MISSING','The final layer has no direct mlp.down_proj for this exact variant.','The final layer is routed MoE and owns experts/shared experts. The named selector is last-layer mlp.down_proj; an expert projection or whole combined output cannot be substituted silently.'
    if model=='glm51' and role in ('decoder.dynamic_quant_projection','decoder.local_column_projection'):
        return 'INCOMPATIBLE','The declared official BF16 configuration has no W8A8 DQ/QMM boundary.','This prediction explicitly assumes no CLI quantization override. The named providers select actual INT8 weights and scales and require a reviewed quantization method; the unquantized linear cannot satisfy that operand contract.'
    if model=='glm51' and (c['id'] in ('b3.row2.weight_requant','b3.row2.weight_bit_corruption','b3.row21.weight_scale_corruption') or c['id'].startswith('generic.weight.')):
        return 'INCOMPATIBLE','The current projection-weight variants require INT8 storage, absent in the declared BF16 profile.','weights.activate requires INT8 in its common projection-weight branch, including generic weight handlers; only vocabulary_zero has a distinct floating-point path. The scale-corruption variant also requires actual quantization scales. No CLI quantization override is assumed.'
    if model=='glm51' and role in ('decoder.input_and_post_attention_norm','decoder.generic_activation','decoder.mlp_output'):
        return 'ADAPTER_MISSING','The current MLA module/Norm reader adapter explicitly excludes sparse MLA.','The configuration index_topk selects is_sparse=True and Ascend passes this into use_sparse. mla_norm_protocol and mla_module_protocol delegate to dense_layer, which requires owner.use_sparse is False. A shared DeepseekV2 class name does not supply sparse indexer consumer or recovery evidence; this is an adapter gap, not absence of Norm or MoE.'
    if model=='glm51' and role=='decoder.swiglu_output':
        return 'ADAPTER_MISSING','The current MLA SwiGLU selector requires dense MLA, direct Q and W8A8 projection readers.','GLM-5.1 has real dense-layer SwiGLU operators, but mla_local_protocol delegates to the non-sparse module adapter, requires q_lora_rank=None and actual W8A8 projections. The selected configuration is sparse MLA, q_lora_rank=2048 and BF16. The existing selector cannot grant this named variant.'
    if model=='glm51' and role=='attention.rope':
        return 'ADAPTER_MISSING','The installed MLA rotary adapter resolves a different backend owner chain.','The model calls self.mla_attn; mla_rope.backend resolves parent.attn.impl. The fallback fused attention source is not admitted for DeepseekV2. Row6 has no MLA position_clip handler. Rotary encoding exists; its current numeric provider is missing.'
    if model=='glm51' and c['id']=='b3.row20.input_buffer_swap':
        return 'ADAPTER_MISSING','The Native input provider has no reviewed GLM-DSA decoder residual contract.','The inherited DeepseekV2DecoderLayer is rejected by the actual native.decoder source contract probe. Width compatibility does not establish the residual buffer consumer/lifecycle proof.'
    if model=='deepseek_v41':
        if role=='attention.output_projection':
            return 'ADAPTER_MISSING','The named output-projection selector does not describe the V4.1 low-rank output chain.','V4.1 owns wo_a and wo_b, not o_proj. Both use return_bias=False and the parent executes dsa_v41_forward. Existing projection preflight requires a tuple-returning ordinary output projection and reviewed reader ownership; mapping wo_b by name alone does not prove it.'
        if role in ('decoder.dynamic_quant_projection','decoder.local_column_projection'):
            return 'ADAPTER_MISSING','The current DQ/QMM cohort adapter does not cover V4.1 attention or fused shared experts.','Attention uses wq_a/wq_b/wkv/wo_a/wo_b with return_bias=False, outside the ordinary tuple-returning projection contract. All decoder MLPs are MoE; shared experts can enter A8_INT_FUSED, A8_MXFP_FUSED or LINEAR_WRAPPER. The MLA local adapter explicitly excludes shared experts, and its direct-Q condition conflicts with q_lora_rank=1280. Neither W4A8 nor W8A8 metadata supplies the missing fused consumer/lifetime adapter.'
        if role=='decoder.swiglu_output':
            return 'ADAPTER_MISSING','The selected V4.1 shared activation is clamped and can be bypassed by fused execution.','The configuration swiglu_limit=10 selects SiluAndMulWithClamp, whereas the current activation protocol admits SiluAndMul/AscendSiluAndMul. Shared-expert execution can bypass the Python activation. A plain SwiGLU output hook is not this execution boundary.'
        if role in ('decoder.input_and_post_attention_norm','decoder.generic_activation','decoder.mlp_output'):
            return 'ADAPTER_MISSING','V4.1 DSA and HC readers require their own numeric consumption and recovery adapter.','Input Norm feeds vllm::dsa_v41_forward and attention/MoE outputs feed _C_ascend::npu_hc_post. Neither opaque reader is in the current daily reader families. The Qwen HC protocol binds AscendTextGatedResidual and Qwen4ExpDecoderLayer, not V4.1 HC pre/post operators; the MLA protocol binds a different backend. Real RMSNorm/MoE modules exist, but their current reader and lifetime proofs do not compose.'
        if role in ('decoder.lm_head','decoder.logits'):
            return 'ADAPTER_MISSING','The real EngramModelState is outside the current head-state adapter.','V4.1 selects EngramModelState through get_model_state_cls. head_protocol permits AscendModelState for an unwrapped model or the two Qwen hybrid states for a language wrapper. Inherited logits computation alone does not prove Engram execution completion and lookback/replay cleanup; the explicit MODEL_STATE_ADAPTER_REQUIRED guard rejects this composition.'
        if role=='attention.rope':
            return 'ADAPTER_MISSING','The V4.1 rotary encoding is inside the DSA projection/cache chain.','V4.1 uses ComplexExpRotaryEmbedding and dsa_attn, unlike the current Qwen fused rotary or parent.attn.impl MLA adapters. The actual V4.1 source fails the rope.attention source contract; changing its complex rotation or position clipping needs a separate provider.'
        if c['id']=='b3.row20.input_buffer_swap':
            return 'ADAPTER_MISSING','The Native input adapter does not establish the V4.1 HC residual buffer contract.','The actual V4.1 decoder source is rejected by native.decoder. HC transforms the hyper-connection residual around attention and MoE; matching hidden width alone cannot establish a safe input-buffer swap.'
    if kind=='sampling' and image=='qwen4':
        return 'ADAPTER_MISSING','The V2 sampler lacks the reviewed Python exponential-noise operand.','sampling.validate explicitly rejects the V2 sampler for this variant; a logits edit is a different mechanism.'
    return None


def main(product):
    product=Path(product).resolve();sys.path.insert(0,str(product))
    from fault_injection.b3.composition_gate import ADAPTERS
    from fault_injection.b3.composition_prediction import predict
    receipt=read(OUT/'a4-corrected-identities-20261212.json')
    archive=OUT/receipt['archive']['path'];assert sha(archive)==receipt['archive']['sha256']
    contracts=read(OUT/'boundary-contracts-v3.json')['contracts']
    specs=read(OUT.parent/'p3-component-specs-20261210.json')['entries']
    product_names=('attention.py','runtime.py','vision.py','role_profiles.py','role_binding.py','weights.py','sampling.py','mla_component_reader.py','mla_norm_protocol.py','mla_module_protocol.py','mla_local_protocol.py','mla_rope.py','native.py','stack.py','reviewed_source_contracts.py','reviewed_source_contracts_030.py','reviewed_source_contracts_qwen4.py','head_protocol.py','qwen_projection_protocol.py','qwen_hc_protocol.py','daily_consumers.py','operator_readers.py')
    product_text={n:(product/'fault_injection/b3'/n).read_text(encoding='utf8') for n in product_names}
    assert "type(impl).__name__!='AscendAttentionBackendImpl'" in product_text['attention.py']
    assert "weight.ndim!=5" in product_text['vision.py']
    assert "('last', ('mlp.down_proj',))" in product_text['role_profiles.py']
    assert 'weight.dtype == torch.int8' in product_text['weights.py']
    assert 'B3_V2_SAMPLER_NO_PYTHON_NOISE_OPERAND' in product_text['sampling.py']
    assert 'owner.use_sparse is False' in product_text['mla_component_reader.py']
    assert 'dense_layer(owner,profile)' in product_text['mla_norm_protocol.py']
    assert 'check_mla(registry,decoder,runner)' in product_text['mla_module_protocol.py']
    product_refs=[dict(path=str(product/'fault_injection/b3'/n),sha256=sha(product/'fault_injection/b3'/n),kind='product_implementation') for n in product_names]
    results=[];pending=[];graph_payloads={}
    with zipfile.ZipFile(archive) as z:
        for key,item in receipt['models'].items():
            model,image=key.rsplit('-',1)
            if item['status']=='ARCHITECTURE_NOT_REGISTERED':
                pending.append(dict(model=model,image=image,status='ENVIRONMENT_ARCHITECTURE_UNAVAILABLE',requires='Separate registry closure proof; no fabricated model graph'))
                continue
            raw=z.read(key+'.json');assert hashlib.sha256(raw).hexdigest()==item['graph_sha256'];g=json.loads(raw)
            if model=='glm51':
                tree=SourceTree(SOURCE/image,read(LOCAL/image/'manifest.json')['files'])
                g=compose(g,[calls(tree,'vllm_ascend.ops.mla.AscendMultiHeadLatentAttention.__init__',g['image_digest'])])
            else:
                tree=SourceTree(SOURCE/image,read(LOCAL/image/'manifest.json')['files'])
                g=compose(g,[calls(tree,'vllm_ascend.ops.fused_moe.shared_experts.AscendSharedExperts._finish_shared_mlp',g['image_digest'])])
            for path,h in g['source_files'].items():assert sha(SOURCE/image/path)==h
            graph_payloads[key+'.json']=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode()
            prefix='vllm_ascend/models/deepseek_v41/'
            paths=[prefix+'model.py',prefix+'vl_model.py',prefix+'vision.py'] if model=='deepseek_v41' else ['vllm/model_executor/models/deepseek_v2.py','vllm_ascend/ops/mla.py']
            framework_refs=[dict(path=p,sha256=g['source_files'][p]) for p in paths]
            if model=='glm51':
                config_path=OUT/'glm51-public-metadata/config.json';cfg=read(config_path)
                assert cfg['architectures']==['GlmMoeDsaForCausalLM'] and cfg['index_topk']==2048
                assert cfg['num_hidden_layers']>cfg['first_k_dense_replace'] and cfg['moe_layer_freq']==1
                assert cfg['dtype']=='bfloat16' and not cfg.get('quantization_config')
                assert cfg['q_lora_rank']==2048
                assert "getattr(decoder.config,'q_lora_rank',False) is None" in product_text['mla_local_protocol.py']
                assert "getattr(parent,'attn',None)" in product_text['mla_rope.py']
                from fault_injection.b3.stack import StackAdapter
                for source_key in ('native.decoder','rope.attention'):
                    probe=StackAdapter().check_source(source_key,SOURCE/image/paths[0])
                    assert not probe.get('admissible',False),(image,source_key,probe)

                text=(SOURCE/image/paths[0]).read_text(encoding='utf8')
                assert 'self.mla_attn =' in text
                assert 'self.is_v32 = hasattr(config, "index_topk")' in text and 'is_sparse=self.is_v32' in text
                assert 'use_sparse=mla_modules.is_sparse' in (SOURCE/image/paths[1]).read_text(encoding='utf8')
            else:
                meta=item['metadata']['artifact_variants']['w4a8'];config_path=Path(meta['evidence'][0]['path']);cfg=read(config_path)
                text=(SOURCE/image/(prefix+'vision.py')).read_text(encoding='utf8')
                assert 'self.proj = nn.Linear(3 * config.vision_patch_size**2, config.vision_dim)' in text
                text=(SOURCE/image/(prefix+'model.py')).read_text(encoding='utf8')
                assert 'self.mlp = DeepseekV41MoE(' in text and 'self.v41_impl = get_v41_cp_classes()[1](' in text
                assert cfg['text_config']['q_lora_rank']==1280 and cfg['text_config']['swiglu_limit']==10
                assert 'self.act_fn = SiluAndMulWithClamp(swiglu_limit)' in text
                assert 'return EngramModelState' in text and 'self.wo_b = RowParallelLinear(' in text
                assert 'torch.ops.vllm.dsa_v41_forward(' in text and 'torch.ops._C_ascend.npu_hc_post(' in text
                assert 'return_bias=False' in text and 'self.o_proj =' not in text
                assert "getattr(module,'return_bias',None) is True" in product_text['qwen_projection_protocol.py']
                assert 'EngramModelState' not in product_text['head_protocol.py']
                assert all(name not in product_text['daily_consumers.py']+product_text['operator_readers.py'] for name in ('dsa_v41_forward','npu_hc_post'))
                shared_path='vllm_ascend/ops/fused_moe/shared_experts.py'
                shared=(SOURCE/image/shared_path).read_text(encoding='utf8')
                assert all(name in shared for name in ('A8_INT_FUSED','A8_MXFP_FUSED','_finish_linear_wrapped_mlp'))
                framework_refs.append(dict(path=shared_path,sha256=sha(SOURCE/image/shared_path)))
                from fault_injection.b3.stack import StackAdapter
                for source_key in ('native.decoder','rope.attention'):
                    probe=StackAdapter().check_source(source_key,SOURCE/image/(prefix+'model.py'))
                    assert not probe.get('admissible',False),(image,source_key,probe)
            refs=product_refs+[dict(path=str(config_path),sha256=sha(config_path),kind='model_configuration')]
            context=dict(implementation=g['root'],image_digest=g['image_digest'],evidence=refs,
                deployment=dict(tp=2,pp=1,dp=1,pcp=1,dcp=1,eager=True,speculative=False,
                    quantization='none; no CLI override' if model=='glm51' else 'archived W4A8/W8A8; only quantization-independent exclusions here'),
                deployment_status='STATIC_DECLARED_PROFILE_NOT_DEVICE_EVIDENCE')
            for c in contracts:
                d=decision(c,model,image)
                if d is None:
                    pending.append(dict(model=model,image=image,internal_name=c['id'],status='SOURCE_REVIEW_PENDING_NOT_DYNAMIC_BRANCH'));continue
                state,reason,fact=d
                review=dict(contract=c['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),
                    implementation=g['root'],image_digest=g['image_digest'],context_sha256=digest(context),
                    exclusion=dict(state=state,reason=reason,decisive_fact=fact,evidence=framework_refs+refs,confidence='HIGH'))
                prediction=compile_prediction(c,g,specs,review,ADAPTERS,predict,context)
                assert prediction['state']=='EXPECTED_CLOSED'
                results.append(dict(model=model,image=image,internal_name=c['id'],review=review,context=context,prediction=prediction))
    graph_archive=OUT/'a4-exclusion-graphs-20261212.zip'
    with zipfile.ZipFile(graph_archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,raw in graph_payloads.items():z.writestr(name,raw)
    out=dict(status='PARTIAL_REVIEW_NOT_A4_FREEZE',results=results,pending=pending,identity_receipt='a4-corrected-identities-20261212.json',
        graph_archive=dict(path=graph_archive.name,sha256=sha(graph_archive),members={n:hashlib.sha256(v).hexdigest() for n,v in graph_payloads.items()}),qualification_granted=False)
    (OUT/'a4-corrected-exclusions-20261212.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({key:sum(r['model']+'-'+r['image']==key for r in results) for key in receipt['models']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('product');main(p.parse_args().product)
