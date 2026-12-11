"""Compile completed semantic joins into per-role runtime declarations.

Identical variant proofs may be shared. Different proofs stay under exact
variant keys, selected before live preflight; role binding alone grants no
variant. No trial or qualification result is created by this build step.
"""
import hashlib
import json
import zipfile
from pathlib import Path
from framework_analysis.composition_v3 import compile_facts
from prepare_p3_static_sources import SOURCE

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'


def augment(image, roles, declarations):
    folder=DOC/'weekend-20261211'
    review_paths=[folder/name for name in ('glm-norm-semantic-review-v3.json','glm-mlp-semantic-review-v3.json',
                                         'glm-activation-semantic-review-v3.json','glm-kv-semantic-review-v3.json',
                                         'glm-head-semantic-review-v3.json','glm-attention-semantic-review-v3.json',
                                         'glm-sampling-semantic-review-v3.json','glm-native-kv-semantic-review-v3.json',
                                         'glm-last-projection-semantic-review-v3.json','glm-collective-semantic-review-v3.json',
                                         'v2lite-head-semantic-review-v3.json','v2lite-norm-semantic-review-v3.json','glm51-head-semantic-review-v3.json','glm51-sampling-semantic-review-v3.json','glm51-collective-semantic-review-v3.json','deepseek_v41-collective-semantic-review-v3.json',
                                         'v2lite-weight-semantic-review-v3.json','v2lite-sampling-semantic-review-v3.json',
                                         'v2lite-activation-semantic-review-v3.json','v2lite-collective-semantic-review-v3.json','v2lite-local-semantic-review-v3.json',
                                         'qwen38-head-semantic-review-v3.json','qwen4-head-semantic-review-v3.json','qwen-dense-semantic-review-v3.json',
                                         'qwen-activation-semantic-review-v3.json','qwen-projection-semantic-review-v3.json',
                                         'qwen38-collective-semantic-review-v3.json','qwen38-sampling-semantic-review-v3.json','qwen-rope-semantic-review-v3.json','qwen-kv-semantic-review-v3.json','qwen-vision-semantic-review-v3.json','qwen-attention-output-semantic-review-v3.json','qwen-local-semantic-review-v3.json','qwen-qsa-semantic-review-v3.json','qwen-hc-semantic-review-v3.json')]
    review_paths=[p for p in review_paths if p.exists()]
    if not review_paths:return {}
    contracts={r['id']:r for r in json.loads((folder/'boundary-contracts-v3.json').read_bytes())['contracts']}
    specs=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    archive=folder/'glm-source-graphs-r2.zip'
    receipt=json.loads((folder/'glm-graph-r2-receipt.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive']['sha256']
    with zipfile.ZipFile(archive) as z:
        raw=z.read(image+'/e6b10a0f5329bdeb3eb8.json')
    assert hashlib.sha256(raw).hexdigest()==receipt[image]['sha256']
    graph=json.loads(raw)
    # Verify all graph citations against the installed source archive, not
    # merely against hashes asserted by a review document.
    for relative,expected in graph['source_files'].items():
        assert hashlib.sha256((SOURCE/image/relative).read_bytes()).hexdigest()==expected
    groups={};sources={}
    packets=[]
    for review_path in review_paths:
        data=json.loads(review_path.read_bytes());selected_specs=list(specs)
        if not any(p['image']==image for p in data['results']):continue
        selected_graph=graph
        if data.get('graph_archive'):
            assert Path(data['graph_archive']).name==data['graph_archive']
            assert Path(data['graph_receipt']).name==data['graph_receipt']
            extra_archive=folder/data['graph_archive']
            extra_receipt=json.loads((folder/data['graph_receipt']).read_bytes())
            assert hashlib.sha256(extra_archive.read_bytes()).hexdigest()==extra_receipt['archive_sha256']
            with zipfile.ZipFile(extra_archive) as z:extra_raw=z.read(image+'.json')
            assert hashlib.sha256(extra_raw).hexdigest()==extra_receipt['graphs'][image]['sha256']
            selected_graph=json.loads(extra_raw)
            for relative,expected in selected_graph['source_files'].items():
                assert hashlib.sha256((SOURCE/image/relative).read_bytes()).hexdigest()==expected
        if data.get('specification_supplement'):
            extra=json.loads((folder/data['specification_supplement']).read_bytes())
            from framework_analysis.composition_v3 import digest
            assert extra['base_sha256']==digest(specs),'V3_SUPPLEMENT_BASE_CHANGED'
            selected_specs+=extra['entries']
        packets.extend((review_path,selected_specs,selected_graph,p) for p in data['results'])
    for review_path,selected_specs,selected_graph,packet in packets:
        if packet['image']!=image:continue
        review=packet['review'];contract=contracts[packet['internal_name']]
        facts=compile_facts(contract,selected_graph,selected_specs,review)
        assert facts==packet['facts'],'V3_COMPILED_FACTS_DRIFT'
        assert all(p['state']=='MATCHED' for p in facts['conditions'].values()),'V3_ROLE_NOT_COMPOSABLE'
        role=contract['role'];assert role in roles
        assert json.dumps(roles[role]['selector'])==json.dumps(review['selection']),'V3_SELECTOR_DRIFT'
        model=review['implementation'].replace(':','.')
        proof=dict(conditions=facts['conditions'],source_evidence=review['source_evidence'],
            runtime_requirements=[],source_review_sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),
            binding_scope=review['selection'],qualification_granted=False)
        if review.get('coverage'):proof['coverage']=review['coverage']
        if review.get('runtime_requirement'):
            assert review['runtime_requirement'] in ('glm_causal_full_attention','glm_standard_head','glm_v1_sampling','glm_native_vtail','glm_last_projection','ordinary_standard_head','mla_decoder_norm','mla_projection_weight','mla_module_outputs','mla_local_projections','qwen_wrapped_standard_head','qwen_dense_decoder','qwen_standard_projections','qwen_fused_rope','qwen_full_attention_kv','qwen_visual_patch','qwen_attention_output','qwen_local_projections','qwen_qsa_shared_quant','qwen_hc_moe_output')
            proof['runtime_requirements']=[review['runtime_requirement']]
        if role in ('decoder.mlp_output','decoder.swiglu_output','decoder.generic_activation','attention.full_attention_backend') or review.get('runtime_requirement') in ('glm_native_vtail','glm_last_projection','mla_projection_weight','mla_local_projections'):
            components={b['component'] for b in review['boundaries'].values()}
            proof['protocols']=[s for s in selected_specs if s['image']==image and s['component'] in components]
            if role in ('decoder.mlp_output','decoder.swiglu_output') and not review.get('runtime_requirement'):
                assert model=='vllm.model_executor.models.glm4.Glm4ForCausalLM','V3_EXPLICIT_MLP_PROTOCOL_REQUIRED'
                proof['runtime_requirements']=['dense_unquantized_glm_mlp_helper' if image=='qwen4' else 'dense_unquantized_glm_mlp']
            for spec in proof['protocols']:
                for ref in spec['source_evidence']:
                    assert hashlib.sha256((SOURCE/image/ref['path']).read_bytes()).hexdigest()==ref['sha256']
                    sources[ref['path']]=ref['sha256']
            if role in ('decoder.mlp_output','decoder.generic_activation'):
                from framework_analysis.sources import SourceTree
                from framework_analysis.profile_review import evidence
                from prepare_p3_static_sources import LOCAL
                tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
                if review.get('runtime_requirement')=='qwen_dense_decoder':
                    names=['vllm.model_executor.models.qwen2_moe.Qwen2MoeMLP' if image=='026' else 'vllm.model_executor.models.qwen3_moe.Qwen3MoeMLP']
                elif review.get('runtime_requirement')=='qwen_hc_moe_output':
                    names=['vllm.models.qwen4_exp.amd.model.Qwen4ExpSparseMoeBlock']
                elif review.get('runtime_requirement')=='mla_module_outputs':
                    names=['vllm.model_executor.models.deepseek_v2.DeepseekV2MLP','vllm.model_executor.models.deepseek_v2.DeepseekV2MoE']
                    if role=='decoder.generic_activation':names.append('vllm.model_executor.models.deepseek_v2.DeepseekV2MLAAttention')
                else:
                    names=['vllm.model_executor.models.llama.LlamaMLP']
                    if role=='decoder.generic_activation':names.append('vllm.model_executor.models.glm4.Glm4Attention')
                for name in names:
                    ref=evidence(tree,name)
                    roles[role]['implementations'][name]=dict(family='mlp' if name.endswith(('MLP','MoE')) else 'attention',**ref)
        if review.get('runtime_requirement')=='qwen_qsa_shared_quant':
            from framework_analysis.sources import SourceTree
            from framework_analysis.profile_review import evidence
            from prepare_p3_static_sources import LOCAL
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            name='vllm_ascend.models.qwen4_exp.qsa.AscendQwen4ExpQSAQKVIndexerLinear'
            ref=evidence(tree,name)
            roles[role]['implementations'][name]=dict(family='linear',**ref)
            components={b['component'] for b in review['boundaries'].values()}
            proof['protocols']=[s for s in selected_specs if s['image']==image and s['component'] in components]
        variants=groups.setdefault((model,role),{})
        assert contract['id'] not in variants,'V3_DUPLICATE_VARIANT_REVIEW'
        variants[contract['id']]=proof
        for ref in review['source_evidence']:
            sources[ref['path']]=ref['sha256']
    for (model,role),variants in groups.items():
        proof=next(iter(variants.values()))
        if all(p==proof for p in variants.values()):
            proof=dict(proof,reviewed_internal_names=sorted(variants))
        else:
            # Binding checks only common requirements. Full conditions and
            # variant-specific requirements are selected by exact name at
            # preflight; no union of positive conditions is permitted.
            refs={json.dumps(r,sort_keys=True):r for p in variants.values() for r in p['source_evidence']}
            protocols={json.dumps(r,sort_keys=True):r for p in variants.values() for r in p.get('protocols',roles[role]['protocols'])}
            common=set.intersection(*(set(p['runtime_requirements']) for p in variants.values()))
            proof=dict(source_evidence=list(refs.values()),runtime_requirements=sorted(common),
                binding_scope=proof['binding_scope'],qualification_granted=False,
                reviewed_internal_names=sorted(variants),protocols=list(protocols.values()),
                variant_wiring={n:dict(p,reviewed_internal_names=[n]) for n,p in sorted(variants.items())})
        current=declarations.setdefault(model,{})
        if role in current:
            # Replace only these explicitly re-reviewed M1 chains, recording
            # their identity. Other role proofs must never be overwritten.
            assert model in ('vllm.model_executor.models.deepseek_v2.DeepseekV2ForCausalLM',
                'vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration',
                'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration',
                'vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpForConditionalGeneration')
            assert role in ('decoder.lm_head','decoder.logits','decoder.input_and_post_attention_norm','decoder.mlp_output','decoder.swiglu_output',
                            'decoder.generic_activation','decoder.dynamic_quant_projection','attention.output_projection','decoder.final_mlp_output_projection.last_valid_token',
                            'tp.collective_buffers','sampler.exponential_noise','attention.rope','attention.new_key_all_layers','vision.patch_conv3d','attention.full_attention_backend','decoder.local_column_projection','decoder.native_residual_projection')
            assert 'source_review_sha256' not in current[role] and 'variant_wiring' not in current[role]
            from framework_analysis.composition_v3 import digest
            proof['supersedes_m1_wiring_sha256']=digest(current[role])
        current[role]=proof
    return sources
