"""Generate per-installed-stack reading rules; never runtime qualification."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/v1.1-20261206/entry-audit-20261207'
IMAGES = {
    '026': 'sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702',
    'qwen4': 'sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7',
}


def read(name):
    return json.loads((DOC / name).read_bytes())


def source_rows(profile):
    a = read('p3-framework-facts-source-review-20261210.json')['images'][profile]['definitions']
    b = read('p3-framework-component-sources-20261210.json')['definitions']
    c = read('p3-binding-boundary-source-review-20261210.json')['entries']
    rows = [dict(path=r['file'], sha256=r['sha256'], symbol=r['function'], line=r['line']) for r in a]
    rows += [dict(path=r['path'], sha256=r['sha256'], symbol=r['symbol'], line=r['line'])
             for r in b if r['image'] == profile]
    rows += [dict(path=r['path'], sha256=r['file_sha256'], symbol=r['function'], line=r['line'])
             for r in c if r['profile'] == profile]
    return rows


def generate(profile):
    rows = source_rows(profile)
    def refs(*terms):
        selected = [r for r in rows if any(t in r['path'] or t == r['symbol'] for t in terms)]
        assert selected, (profile, terms)
        return selected
    def rule(name, stage, fields, boundary, conditions, *terms):
        return dict(component=name, stage=stage, actual_fields=fields, boundary=boundary,
                    conditions=conditions, source_evidence=refs(*terms), implemented=False)

    rules = [
        rule('module_inventory', 'after_complete_load_and_patches_before_capture',
             ['actual class and MRO', 'all actual parent edges', 'config architecture',
              'postprocessed parameter objects and purposes', 'packed_modules_mapping'],
             'complete runner.load_model return',
             ['Attribute purpose established by reviewed architecture source is authoritative; class alone does not distinguish attention/MLP roles.',
              'packed_modules_mapping describes packing only.', 'Deduplicate within each semantic event, retain every parent edge; reused storage in later steps is a new event.'],
             'load_model', 'process_weights_after_loading'),
        rule('linear_quantization', 'after_complete_load_and_patches_before_capture',
             ['module.quant_method', 'selected implementation object', 'actual parameters, dtype, stride and storage format'],
             'selected quant_method.apply or its producer, one active boundary per event',
             ['Do not infer a selected method from quantized output observations.',
              'W4 packed integers and FP32 bits in INT64 scale require representation-specific handling.',
              ('Original W8A8 may use _chunk_size and weight_1/weight_2 with corresponding scales.'
               if profile == '026' else
               'PreparedLinearInput.quantized/scale/output_dtype are actual producer outputs; do not quantize them again.')],
             '/quantization/methods/'),
        rule('ordinary_paged_kv', 'after_cache_allocation_then_each_execution_step',
             ['get_attention_context(layer_name): metadata, actual layer, kv_cache, layer_slot_mapping',
              'actual layer.impl', 'actual metadata block table and sequence lengths'],
             'actual impl.do_kv_cache_update or active fused write entry',
             ['slot_mapping is read from the current step, never inferred from tensor shape.',
              'A sharing layer can skip writes; do not invent an independent write.',
              'No metadata means profiling/dummy phase: no injection or consumer pass.',
              'Bind allocated views only; incomplete allocation stays pending.'],
             'get_attention_context', '/attention/attention_v1.py'),
        rule('recurrent_gdn_state', 'after_cache_allocation_then_each_execution_step',
             ['forward_context.no_compile_layers[layer_name]', 'self.kv_cache[0] conv state',
              'self.kv_cache[1] recurrent state', 'metadata.spec_state_indices_tensor',
              'metadata.non_spec_state_indices_tensor', 'metadata.num_actual_tokens'],
             'active _forward_core state read/write operation',
             ['Recurrent state indices are not paged slot_mapping.',
              'Resolve speculative/non-speculative and prefill/decode branches from this step.',
              'Shared cache specification does not make conv and recurrent state the same role.'],
             '/ops/gdn.py' if profile == '026' else '/attention/gdn.py'),
        rule('norm', 'after_patches_and_each_call',
             ['actual module class', 'active forward/forward_oot callable', 'actual residual argument'],
             'one of ordinary Norm, Add+Norm or the actually selected fused entry',
             ['Tensor/tuple return and in-place residual behavior follow the active branch.',
              'Do not install both outer module and inner fused mutations for one event.'],
             '/ops/layernorm.py'),
        rule('rope', 'after_patches_and_each_call',
             ['active callable', 'positions', 'cos_sin', 'actual q/k operands', 'gate branch'],
             'standalone rotary or selected split_qkv_rmsnorm_mrope entry',
             ['The new stack has additional positions/weight_offset arguments.',
              'The separate gate-output variant mutates an output buffer; it is not a read operand.',
              'Shared rotary object requires call association, not repeated mutation per alias.'],
             'triton_split_qkv_rmsnorm_mrope'),
        rule('communication', 'after_distributed_initialization_then_each_call',
             ['get_tp_group()', 'get_ep_group() when present', 'group.ranks',
              'group.rank_in_group', 'group.world_size', 'group.device_group', 'actual communicator'],
             'the selected collective entry and its actual group',
             ['Do not derive EP membership from TP size.',
              'Group creation or callable availability alone is not an executed collective.'],
             '/distributed/parallel_state.py'),
        rule('sampling', 'after_platform_patches_then_each_step',
             ['actual runner sampler', 'actual active sampling callable', 'request seed and position',
              'temperature and request-row mapping'],
             'V1 exponential sampling or actual selected V2 implementation',
             ['The new Ascend stack substitutes categorical_sample for the gumbel_sample entry.',
              'Dispatch name is not enough to claim the exponential-noise mechanism exists.',
              'Keep V1/V2 adapters and their semantics distinct.'],
             '/sample/', 'categorical_sample'),
    ]
    if profile == 'qwen4':
        rules.append(rule('qsa_cache', 'after_cache_allocation_then_each_step',
             ['actual QSAKVCache components', 'slot_mapping', 'source_row_map',
              'token_to_req', 'logical_positions', 'seq_lens'],
             'actual QSA cache writer/dispatch entry',
             ['Separate main cache, indexer raw cache and compressed cache.',
              'source_row_map must be preserved when used.',
              'QSA source presence does not imply the loaded model uses QSA.'],
             '/models/qwen4_exp/qsa.py'))
    return dict(schema='p3.framework-read-rules.v1', image_digest=IMAGES[profile], profile=profile,
        status='SOURCE_RULES_REVIEWED_INSTANCE_INTEGRATION_PENDING',
        source_sha_policy='Identify the reviewed installed version once; not per-call source rederivation.',
        inventory_api=dict(format_model_inspection=True, collect_layer_backends=profile != '026',
            fallback='Read actual module, quant_method and backend objects directly when summary API is absent.'),
        lifecycle=['load and patches complete', 'module/parameter binding', 'cache allocation complete',
                   'cache binding', 'install selected boundaries before graph capture', 'read current step metadata'],
        verification=['correct instance and phase', 'actual intended consumer', 'affected range',
                      'injection count', 'duration', 'standard recovery proof'],
        rules=rules, qualification_granted=False)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--check', action='store_true'); args = p.parse_args()
    for profile in IMAGES:
        body = json.dumps(generate(profile), ensure_ascii=False, indent=2) + '\n'
        path = DOC / ('p3-framework-read-rules-' + profile + '-20261210.json')
        if args.check:
            assert path.read_text(encoding='utf8') == body, str(path)
        else:
            path.write_text(body, encoding='utf8', newline='\n')
        print(profile, hashlib.sha256(body.encode()).hexdigest())


if __name__ == '__main__':
    main()
