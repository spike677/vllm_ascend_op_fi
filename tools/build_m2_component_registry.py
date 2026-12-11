"""Compile reviewed M1 inputs; no runtime observations grant adapter support."""
import ast
import hashlib
import json
import pprint
import sys
from pathlib import Path
from prepare_p3_static_sources import SOURCE
from generate_p3_framework_read_rules import DOC, IMAGES

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ('fault-contracts-41.json', 'p3-component-specs-20261210.json',
          'p3-architecture-wiring-20261210.json', 'p3-version-support-prediction-20261211.json')
TYPES = {
    'linear': ('vllm_ascend.ops.linear', ('AscendRowParallelLinear', 'AscendMergedColumnParallelLinear', 'AscendQKVParallelLinear', 'AscendColumnParallelLinear')),
    'norm': ('vllm_ascend.ops.layernorm', ('AscendRMSNorm', 'AscendGemmaRMSNorm')),
    'activation': ('vllm_ascend.ops.activation', ('AscendSiluAndMul',)),
    'head': ('vllm_ascend.ops.vocab_parallel_embedding', ('AscendParallelLMHead',)),
    'mlp': ('vllm.model_executor.models.qwen3_moe', ('Qwen3MoeMLP',)),
    'attention': ('vllm.model_executor.models.qwen3_next', ('Qwen3NextAttention',)),
    'gdn': ('vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn', ('QwenGatedDeltaNetAttention',)),
    'kv': ('vllm.model_executor.layers.attention.attention', ('Attention',)),
    'rope': ('vllm_ascend.ops.rotary_embedding', ('AscendMRotaryEmbedding',)),
    'vision': ('vllm_ascend.ops.conv', ('AscendConv3dLayer',)),
    'sampler_v1': ('vllm_ascend.sample.sampler', ('AscendSampler',)),
    'sampler_v2': ('vllm.v1.worker.gpu.sample.sampler', ('Sampler',)),
}
# These are the reviewed architecture roles, not suffix-based class inference.
ROLES = {
    'tp.collective_buffers': ((), ('communication.TP_collective',)),
    'decoder.mlp_output': (('mlp',), ('Qwen3.8.effective_wiring',)),
    'decoder.generic_activation': (('norm', 'mlp', 'attention', 'gdn'), ('Norm.residual_branches', 'Qwen3.8.effective_wiring', 'GDN.recurrence')),
    'decoder.input_and_post_attention_norm': (('norm',), ('Norm.residual_branches',)),
    'decoder.input_and_post_attention_norm.last_four_comparison': (('norm',), ('Norm.residual_branches',)),
    'decoder.swiglu_output': (('activation',), ('Qwen3.8.effective_wiring',)),
    'decoder.lm_head': (('head',), ('logits.vocabulary_shards',)),
    'decoder.logits': (('head',), ('logits.vocabulary_shards',)),
    'decoder.dynamic_quant_projection': (('linear',), ('W8A8_DYNAMIC.linear',)),
    'decoder.local_column_projection': (('linear',), ('W8A8_DYNAMIC.linear',)),
    'decoder.native_residual_projection': (('linear',), ('W8A8_DYNAMIC.linear',)),
    'decoder.final_mlp_output_projection.last_valid_token': (('linear',), ('Qwen3.8.effective_wiring',)),
    'attention.output_projection': (('linear',), ('Qwen3.8.effective_wiring',)),
    'attention.full_attention_backend': (('kv',), ('KV.paged_attention',)),
    'attention.new_key_all_layers': (('kv',), ('KV.paged_attention',)),
    'attention.rope': (('rope',), ('RoPE.standalone_and_fused',)),
    'vision.patch_conv3d': (('vision',), ('vision.patch_conv3d',)),
    'sampler.exponential_noise': (('sampler_v1', 'sampler_v2'), ('sampling.V1', 'sampling.V2')),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_rules(product):
    inputs = {name: sha(DOC / name) for name in INPUTS}
    selectors_path = Path(product) / 'fault_injection/b3/role_profiles.py'
    inputs['role_profiles.py'] = sha(selectors_path)
    selectors = next(ast.literal_eval(n.value) for n in ast.parse(selectors_path.read_bytes()).body
                     if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PROFILES' for t in n.targets))
    specs = json.loads((DOC / INPUTS[1]).read_bytes())['entries']
    wiring = json.loads((DOC / INPUTS[2]).read_bytes())['entries']
    images = {}
    for image, digest in IMAGES.items():
        protocols = {r['component']: r for r in specs if r['image'] == image}
        sources = {}
        model_types = {}
        for row in protocols.values():
            for ref in row['source_evidence']:
                assert sha(SOURCE / image / ref['path']) == ref['sha256']
                sources[ref['path']] = ref['sha256']
        for row in wiring:
            if row['image'] == image:
                for ref in row['sources']:
                    assert sha(SOURCE / image / ref['path']) == ref['sha256']
                    sources[ref['path']] = ref['sha256']
                    module=ref['path'].removesuffix('.py').replace('/','.')
                    for node in ast.parse((SOURCE / image / ref['path']).read_bytes()).body:
                        if isinstance(node,ast.ClassDef):
                            model_types[module+'.'+node.name]=dict(path=ref['path'],sha256=ref['sha256'],line=node.lineno)
        for path in ('vllm/model_executor/custom_op.py', 'vllm/model_executor/layers/rotary_embedding.py',
                     'vllm_ascend/distributed/device_communicators/npu_communicator.py',
                     'vllm/model_executor/layers/rotary_embedding/base.py',
                     'vllm/model_executor/layers/linear.py', 'vllm/model_executor/layers/layernorm.py',
                     'vllm/model_executor/layers/vocab_parallel_embedding.py',
                     'vllm/v1/sample/sampler.py',
                     'vllm/model_executor/layers/activation.py'):
            if (SOURCE / image / path).is_file():
                sources[path] = sha(SOURCE / image / path)
        if image=='qwen4':
            from review_linear_method_adapter import review
            wrapper=review(SOURCE/image/'vllm_ascend/quantization/method_adapters.py')
            sources[wrapper['path']]=wrapper['sha256']
        types = {}
        effective_types = dict(TYPES)
        if image == '026':
            # qwen3_next imports Qwen2MoeMLP as Qwen3NextMLP in this image.
            effective_types['mlp'] = ('vllm.model_executor.models.qwen2_moe', ('Qwen2MoeMLP',))
        if image == 'qwen4':
            module,names=effective_types['linear']
            effective_types['linear']=(module,(*names,'AscendReplicatedLinear'))
        for family, (module, names) in effective_types.items():
            path = module.replace('.', '/') + '.py'
            source = SOURCE / image / path
            if not source.exists():
                continue
            classes = {n.name: n for n in ast.parse(source.read_bytes()).body if isinstance(n, ast.ClassDef)}
            for name in names:
                if name in classes:
                    node = classes[name]
                    types[module + '.' + name] = dict(family=family, path=path,
                        sha256=sha(source), line=node.lineno, end_line=node.end_lineno)
                    if family=='sampler_v2':
                        types[module + '.' + name]['callable_attributes']=('__call__','sample')
                    sources[path] = sha(source)
        roles = {}
        for role, (families, components) in ROLES.items():
            selected = [protocols[c] for c in components if c in protocols]
            assert selected, (image, role)
            roles[role] = dict(component_type=list(families), role=role,
                selector=None if role=='tp.collective_buffers' else selectors[role],
                implementations={k: v for k, v in types.items() if v['family'] in families},
                protocols=selected, binding_phase='after_load_and_patches_before_arm',
                qualification='UNVERIFIED_BINDING', qualification_granted=False)
        from compile_model_role_wiring import compile_wiring
        model_roles,extra_sources=compile_wiring(image,roles,model_types,wiring)
        sources.update(extra_sources)
        images[digest] = dict(profile=image, roles=roles, protocols=protocols, sources=sources,model_types=model_types,
                             model_role_wiring=model_roles)
    return dict(schema='dcat.component-registry.v1', input_sha256=inputs, images=images,
                qualification_granted=False)


def main(destination, report_name='m2-registry-build-20261211.json'):
    result = compile_rules(destination)
    path = Path(destination) / 'fault_injection/b3/component_rules.py'
    # Deduplicate only byte-equivalent proof values. Individual Qwen roles now
    # have independent v3 joins; never reconstruct every role from one M1 proof.
    shared=[];proofs=[];proof_indexes={}
    for digest,image in result['images'].items():
        models=image.pop('model_role_wiring');indexes={}
        for model,roles in models.items():
            indexes[model]={}
            for role,proof in roles.items():
                key=json.dumps(proof,sort_keys=True,separators=(',',':'))
                if key not in proof_indexes:
                    proof_indexes[key]=len(proofs);proofs.append(proof)
                indexes[model][role]=proof_indexes[key]
        shared.append((digest,indexes))
    suffix='\n'
    # Keep one literal per proof: deeply indented repeated citations otherwise
    # make the generated module exceed normal repository/source limits.
    # This changes formatting only; Python container types and values remain exact.
    suffix+='_WIRING_PROOFS = [\n'+',\n'.join(repr(p) for p in proofs)+'\n]\n'
    for digest,indexes in shared:
        suffix+=f'_WIRING_INDEX = '+pprint.pformat(indexes,width=120,sort_dicts=True)+'\n'
        suffix+=f'REGISTRY["images"][{digest!r}]["model_role_wiring"] = {{model: {{role: _WIRING_PROOFS[index] for role,index in roles.items()}} for model,roles in _WIRING_INDEX.items()}}\n'
    path.write_text('"""Generated from SHA-verified M1 evidence. Do not edit by hand."""\nREGISTRY = '
                    + pprint.pformat(result, width=120, sort_dicts=True) + '\n'+suffix, encoding='utf8')
    report = dict(schema=result['schema'], input_sha256=result['input_sha256'],
        output_sha256=sha(path), images={d: dict(profile=v['profile'], roles=len(v['roles']),
        protocols=len(v['protocols'])) for d, v in result['images'].items()}, qualification_granted=False)
    assert Path(report_name).name==report_name and report_name.endswith('.json')
    (DOC / report_name).write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    main(sys.argv[1],*(sys.argv[2:]))
