"""Reviewed component protocols pinned to the installed source, not observations."""
import hashlib,json
from pathlib import Path
from prepare_p3_static_sources import SOURCE
from generate_p3_framework_read_rules import DOC,IMAGES

def reference(image,path,*needles):
    p=SOURCE/image/path;raw=p.read_bytes();lines=raw.decode('utf8').splitlines()
    refs=[]
    for needle in needles:
        found=[i for i,line in enumerate(lines,1) if needle in line]
        assert found,(image,path,needle)
        refs.append(dict(needle=needle,lines=found))
    return dict(path=path,sha256=hashlib.sha256(raw).hexdigest(),locations=refs)

def main():
    rows=[]
    def add(image,component,boundary,conditions,returns,producer,consumers,semantics,recovery,refs):
        rows.append(dict(image=image,image_digest=IMAGES[image],component=component,boundary=boundary,
            conditions=conditions,returns=returns,producer=producer,consumers=consumers,
            semantics=semantics,recovery=recovery,binding='actual selected callable and buffers after load/cache allocation, all workers before arm; eager only',
            source_evidence=[reference(image,*r) for r in refs],runtime_qualification=False))
    add('026','W8A8_DYNAMIC.linear','AscendW8A8DynamicLinearMethod.apply',
        ['actual INT8 method; _chunk_size selects one vs two QMM calls','postprocessed weight/scale and derived chunk copies'],
        'floating output tensor','npu_dynamic_quant returns quantized_x, pertoken_scale',
        ['single npu_quant_matmul when chunk_size=0','both QMMs read same quantized pair when chunk_size>0; concatenate outputs'],
        'Producer mutation must cover both consumers in chunked mode; per-consumer errors use private copies and explicit scope.',
        'Private result can be discarded after consumers; persistent parameters and every derived chunk copy require exact restoration.',
        [('vllm_ascend/quantization/methods/w8a8_dynamic.py','def apply(','chunk_size =','layer.weight_1 =','layer.weight_2 =')])
    add('qwen4','W8A8_DYNAMIC.linear','AscendW8A8DynamicLinearMethod.apply',
        ['selected method, actual Tensor versus PreparedLinearInput','INT8 path and output dtype; singleton dimension squeeze/unsqueeze'],
        'floating output tensor','Tensor input: npu_dynamic_quant; prepared input: existing quantized/scale/output_dtype',
        ['npu_quant_matmul reads quantized pair plus postprocessed weight and scale'],
        'Prepared input must not be quantized again; wrap direct apply as well as module forward.',
        'Preserve input packet identity/lifetime; discard private faulty packet; restore persistent weight and derived scale.',
        [('vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py','def prepare_input_for_overlap','if isinstance(x, PreparedLinearInput)','def process_weights_after_loading')])
    add('qwen4','QSA.shared_DQ','_qsa_shared_dynamic_quant_with_output',
        ['fuse_indexer_projection selects fused projection (different branch)','separate projections: prepare_qsa_dynamic_quant produces one shared packet','use_fused_qsa_prepare selects two downstream preparation routes'],
        'writes output and gate, returns None','prepare_qsa_dynamic_quant(layer.qkv_proj, hidden_states)',
        ['qkv_proj.quant_method.apply','indexer.index_qk_proj.quant_method.apply directly or via _run_qsa -> indexer with prepared_input'],
        'Modify producer once for all shared readers; single-consumer variant uses a separate packet. Fused-projection branch is reviewed independently.',
        'Packet lifetime ends after both projections, then request-state reset covers main/indexer/compressor caches; current reset adapter does not support QSA.',
        [('vllm_ascend/models/qwen4_exp/qsa.py','def _qsa_shared_dynamic_quant_with_output','if layer.fuse_indexer_projection:','prepared = prepare_qsa_dynamic_quant','index_projection = index_qk_proj.quant_method.apply','projection_input = hidden_states if prepared_input is None else prepared_input')])
    for image in IMAGES:
        add(image,'Norm.residual_branches','actual forward_oot selected by Ascend custom-op dispatch',
            ['residual is None vs present','ordinary RMSNorm vs Gemma (weight offset 1)','bias/custom fused path is a separate branch'],
            'no residual: Tensor; residual branch: (normalized tensor, updated residual)',
            'npu_rms_norm / DeviceOperator.npu_gemma_rms_norm / npu_add_rms_norm or bias operator',
            ['decoder consumes normalized activation and forwards updated residual separately'],
            'Output scaling is an output proxy; changing normalization variance requires the matching branch semantics. Do not modify tuple/residual as one tensor.',
            'Private outputs discarded after consumption; any in-place residual mutation requires ownership-aware exact rollback.',
            [('vllm_ascend/ops/layernorm.py','def forward_oot(','if residual is not None:','return x, residual')])
        patch='vllm_ascend/patch/worker/patch_qwen3_5.py'
        add(image,'Qwen3.8.effective_wiring','Qwen3NextAttention.forward and GDN base replacements',
            ['026: not is_310p worker-import branch' if image=='026' else 'STANDARD_WORKER_PATCHES hardware capability',
             'config.layer_types selects full attention versus GDN; model_type chooses fused QKV/RMSNorm/mRoPE',
             'Qwen3.8 dense MLP is not Qwen4 routed MoE'],
            'attention output plus caller-defined residual state','quantized qkv or GDN projections',
            ['active full-attention implementation or GDN recurrent update','attention output projection and decoder residual/MLP'],
            'Class definition alone is insufficient: the worker import replaces functions before model use.',
            'Paged and GDN states require separate lifetime proofs; enabled speculative branches cannot be inferred from main-model paths.',
            [(patch,'Qwen3NextAttention.forward =','_GDN_PATCH_TARGET._forward_core ='),('vllm_ascend/patch/worker/__init__.py','import vllm_ascend.patch.worker.patch_qwen3_5')])
    add('qwen4','Qwen4.effective_wiring','Ascend model package -> .model -> upstream constructor globals',
        ['layer_types selects GDN or attention','indexer_n_heads present selects QSA; absent selects Qwen3NextAttention','PLE layer ids, PCP and SP change owners/groups','MTP export resolves .mtp instead of .model'],
        'upstream model outputs; Ascend replaces device-specific entries','upstream decoder constructor and config',
        ['Ascend QSA','AscendTextGatedResidual for attention and MLP','Qwen4ExpSparseMoeBlock','PCP-specific PLE when PCP>1'],
        'Norm roles must include HC fused entries; linear-only target assumptions do not cover routed experts or all QSA projections.',
        'All actual TP/EP/PCP groups and state owners must be enumerated; no supported/NA claim from architecture label alone.',
        [('vllm_ascend/models/qwen4_exp/__init__.py','def __getattr__','module ='),
         ('vllm_ascend/models/qwen4_exp/model.py','upstream_model.Qwen4ExpQSAAttention =','upstream_model.GatedResidual =','upstream_model.Qwen4ExpPLELayer ='),
         ('vllm/models/qwen4_exp/amd/model.py','if layer_type == "linear_attention":','use_qsa =','self.mlp = Qwen4ExpSparseMoeBlock')])
    add('qwen4','KV.group_layout','KVCacheGroup.kv_cache_specs and runner.kv_caches',
        ['no speculative configuration; eager','device-resident default-role groups only','FullAttentionSpec or MambaSpec; actual group layer set matches mapping'],
        'layer names map to exact spec; static_forward_context layer cache exposes live tensor views',
        'init_kv_cache allocates pools and binds layer views',
        ['attention slot-mapped reads/writes','GDN convolution and SSM views'],
        'The new group has no kv_cache_spec singular field; adapting the legacy UniformType path alone is insufficient.',
        'Drain; invalidate prefix; all workers prepare view identities; verify pool ownership and no parameter alias; clear and verify every reviewed view. Unreviewed host/indexer pools require rebuild.',
        [('vllm/v1/kv_cache_interface.py','class KVCacheGroup:','kv_cache_specs: dict','def layer_names'),
         ('vllm/v1/worker/gpu/model_runner.py','kv_caches_dict = init_kv_cache(','self.kv_caches = [')])
    add('026','sampling.V1','AscendTopKTopPSampler.forward_native -> random_sample',
        ['random branch, not all-greedy','actual top-k/top-p and per-request generators','separate stream is joined before consuming q'],
        'sampled token indices plus requested logits/logprobs',
        'probability tensor and exponential q generated on global stream',
        ['probs.div_(q).argmax selects next token','caller returns selected token and requested score view'],
        'Noise injection at q/probs belongs to the random branch; do not claim it covers greedy argmax or rejection sampling.',
        'Use request-scoped buffers, preserve RNG contract; no mutation of persistent generator state without its own restoration proof.',
        [('vllm_ascend/sample/sampler.py','def random_sample(','q.exponential_()','wait_stream(global_stream())','def forward_native')])
    add('qwen4','sampling.V2','registered gumbel_sample override -> categorical_sample',
        ['kernel override registry selects NPU categorical implementation','normal sample uses apply_temperature=False and is_drafting=False','drafting, bias, cache and row mapping are distinct branches'],
        'sampled token tensor; SamplerOutput reshapes to request rows',
        'processed_logits with penalties, temperature and top-k/top-p plus seed, position and expanded request mapping',
        ['categorical main kernel','sampler logprob calculation and sampled_token_ids'],
        'Do not intercept obsolete V1 random_sample in V2. Binding must confirm the cached imported callable and override identity.',
        'Private logits/noise buffers end after sampling. Draft cache source/row mapping explicitly rejected by this NPU implementation; enabled MTP needs separate state proof.',
        [('vllm_ascend/triton_kernel_overrides.py','vllm.v1.worker.gpu.sample.gumbel.gumbel_sample'),
         ('vllm_ascend/ops/triton/sample/categorical_sample.py','def _categorical_sample_main(','if logits_cache_row_mapping is not None:','if logits_cache_source is not None:'),
         ('vllm/v1/worker/gpu/sample/sampler.py','sampled = gumbel_sample(','sampled_token_ids=sampled.view')])
    add('qwen4','logits.vocabulary_shards','LogitsProcessor.forward / _apply_head / _get_logits',
        ['logits_as_input bypasses lm_head','head_dtype can select F.linear instead of quant_method.apply','skip_gather yields local shard; gather can return None on non-destination workers','org_vocab_size removes padded rows'],
        'full logits, local shard, or None according to branch',
        'lm_head quant_method.apply or explicit dtype projection',
        ['TP gather/all_gather when requested','soft cap/scale','sampler or distributed argmax shortcut'],
        'Recipe target must distinguish sharded weights from gathered logits; non-owner/no-output workers still confirm no mutation.',
        'Restore changed weight rows and derived copies exactly; discard private logits after downstream sampling. Enumerate actual TP and PP owners.',
        [('vllm/model_executor/layers/logits_processor.py','def _apply_head(','if skip_gather:','self._gather_logits(logits)','logits = logits[..., : self.org_vocab_size]')])
    result=dict(schema='p3.reviewed-component-protocols.v1.1',entries=rows,
        status='PARTIAL_S2_S3_SOURCE_REVIEW',remaining=['KV and GDN full per-request lifetime','QSA all state owners','sampling branches','MoE and collective actual reader chain','logits shard/PP conditions'],
        qualification_granted=False)
    (DOC/'p3-component-specs-20261210.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(reviewed_protocols=len(rows),status=result['status'])))

if __name__=='__main__':main()
