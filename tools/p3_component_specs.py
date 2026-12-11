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
    for image in IMAGES:
        add(image,'KV.paged_attention','AscendAttentionBackendImpl cache writer followed by forward_impl',
            ['real step metadata; no dummy/profile pass','current request positions and block tables; prefix and continuing requests retain prior context','KV-sharing consumer may omit its own writer; PCP/DCP have separate row ownership'],
            'attention writes caller output; cache writer updates selected physical slots',
            'projected K/V plus framework slot_mapping',
            ['same-step attention kernel','subsequent steps of the same request or explicitly reused prefix'],
            'Change the actual writer/operand once, not a tensor inferred by shape. Missed write needs expected-versus-retained state and real-reader proof.',
            'Drain affected requests; exact rollback only within owned byte lifetime, otherwise approved state reset and a fresh request. Prefix reset alone clears lookup, not storage.',
            [('vllm_ascend/attention/attention_v1.py','def reshape_and_cache(','attn_metadata.slot_mapping','def forward_impl(')])
        gdn='vllm_ascend/ops/gdn.py' if image=='026' else 'vllm_ascend/attention/gdn.py'
        add(image,'GDN.recurrence','active _forward_core conv/SSM update and core_attn_out assignment',
            ['metadata prefix selects actual layer','speculative and non-speculative token/state indices are separate','prefill initial-state flag differs from continuation/decode; PCP exchanges preceding conv state'],
            'core writes core_attn_out in place; outer forward returns projected output',
            'mixed QKV and a/b gates; conv cache [0], SSM cache [1]',
            ['convolution and gated delta recurrence','output projection','next step recurrent/conv reads'],
            'Recursive state faults are not paged-KV slot faults. Decode reads prior state; new-request initial-state masking must be proven from metadata.',
            'Cover both conv and SSM storage and enabled speculative/checkpoint branches. See state-lifetime audit for opaque kernel limits and reviewed pool reset scope.',
            [(gdn,'def _forward_core(','self_kv_cache = self.kv_cache','ssm_state = self_kv_cache[1]','core_attn_out[:num_actual_tokens]')])
        add(image,'RoPE.standalone_and_fused','selected forward_oot or patched split_qkv_rmsnorm_mrope callable',
            ['actual Qwen attention branch and positions','standalone MRoPE versus fused QKV/RMSNorm; gate output is separate','offsets rejected; new key=None returns (query,None); output dtype and draft/SP branches are explicit conditions'],
            'standalone returns query/key (key may be None); fused path follows selected output-buffer/tuple ABI',
            'projection, position IDs, rotary cache and norm weights',
            ['attention query','new K cache writer','gate branch where emitted'],
            'Changing position input differs from mutating rotated K. Shared callable aliases must be deduplicated per event; cached function references must be bound.',
            'Discard private rotary inputs/outputs after consumer; mutated persistent rotary cache requires exact restoration, and polluted downstream state requires reset.',
            [('vllm_ascend/ops/rotary_embedding.py','def forward_oot(', 'return query, key' if image=='026' else 'return query, None'),
             ('vllm_ascend/patch/worker/patch_qwen3_5.py','Qwen3NextAttention.forward =')])
        add(image,'communication.TP_collective','GroupCoordinator -> actual device communicator -> process group collective',
            ['world_size=1 bypass is not a collective hit','RowParallel output reduction vs ColumnParallel optional gather','actual TP/EP/PCP/SP membership and selected backend; new quantized AR is conditional'],
            'collective output tensor; base all_reduce mutates its input',
            'local projection/expert contribution and explicit group',
            ['distributed collective peers','caller residual/projection or subsequent expert combine'],
            'Entry-buffer quantization and native HCCL interception are different variants. TP group does not establish EP routing or native-call coverage.',
            'All actual members must agree on entry and completion; settle async work before restoring bytes; unresolved collective requires instance/group recovery.',
            [('vllm/distributed/parallel_state.py','def all_reduce(self,','self.device_communicator.all_reduce(input_)'),
             ('vllm/distributed/device_communicators/base_device_communicator.py','dist.all_reduce(input_, group=self.device_group)'),
             ('vllm/model_executor/layers/linear.py','output = tensor_model_parallel_all_reduce(output_parallel)','if self.gather_output and self.tp_size > 1:')])
        add(image,'vision.patch_conv3d','AscendConv3dLayer.forward_oot -> inherited _forward_conv -> F.conv3d',
            ['actual vision tower loaded and patch input present','kernel/stride/layout from real layer; padding and dtype are branch inputs'],
            'convolution output tensor', 'vision patch input and convolution weights/bias',
            ['vision patch embedding reshape and downstream vision transformer'],
            'The installed implementation calls F.conv3d despite its BatchMatMul comment; intercept the actual forward_oot/consumer path, not a class-name assumption.',
            'Restore changed weight/input bytes within lifetime; discard private outputs; clean encoder/request caches if polluted.',
            [('vllm_ascend/ops/conv.py','class AscendConv3dLayer','return self._forward_conv(x)'),
             ('vllm/model_executor/layers/conv.py','x = F.conv3d(')])
    add('qwen4','MoE.router_dispatch_combine','Qwen4ExpSparseMoeBlock -> Qwen3NextSparseMoeBlock -> Ascend MoERunner/routed experts',
        ['router_logits argument may be hidden_states with an internal gate, not scores','selected router computes topk weights/IDs; quant_method and comm method choose actual dispatch','MC2, all-gather, all-to-all and fused shared-expert paths differ; SP can move reduction'],
        'routed output plus optional shared contribution, reshaped to original token rows',
        'internal gate scores -> router topk weights and IDs -> token dispatcher',
        ['dispatched expert GEMMs','combine using routing metadata','shared/routed combine and TP/SP reduction'],
        'Router score noise must precede the selected router. Dropping an MLP output is only a contribution-loss proxy. Public 8 needs same-step dispatch/combine row-to-request evidence.',
        'Request-scoped routing buffers and pending communication must settle; restore persistent expert parameters and derived copies. Do not infer cleanup from output shape.',
        [('vllm/models/qwen4_exp/amd/model.py','class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock)'),
         ('vllm/model_executor/models/qwen3_next.py','hidden_states=hidden_states, router_logits=hidden_states'),
         ('vllm_ascend/ops/fused_moe/fused_moe.py','def _compute_router_logits(','def _combine_shared_and_routed_output('),
         ('vllm_ascend/ops/fused_moe/routed_experts.py','topk_weights, topk_ids = self.router._select_experts('),
         ('vllm_ascend/ops/fused_moe/token_dispatcher.py','torch_npu.npu_moe_distribute_dispatch_v2','torch_npu.npu_moe_distribute_combine_v2')])
    add('qwen4','Norm.hyperconnection','AscendTextGatedResidual.mix / combine_and_mix',
        ['_textgr_enabled selects Ascend vs upstream','prepared gamma and down/up weights; use_combine selects injection output','actual hardware/NZ eligibility selects stock CANN vs decomposed path'],
        '(hidden_states, mixed block input, injection weights or None)',
        'multi-stream hidden states and previous block output/injection',
        ['attention or MoE block input','delayed next hyperconnection combine','final mixer produces sample_hidden_states'],
        'Not an ordinary one-output RMSNorm. Existing input_layernorm/post_attention_layernorm role cannot silently stand for this fused normalization/mixing entry.',
        'Per-step temporary tensors discarded; gamma, prepared NZ and packed derived weights restored together if changed. Delayed combine state must complete before cleanup.',
        [('vllm_ascend/models/qwen4_exp/hc_fused.py','def mix(self,','torch.ops.cann_ops_transformer.text_gated_residual(','def combine_and_mix('),
         ('vllm/models/qwen4_exp/amd/model.py','self.attn_hyper_connection = GatedResidual(','self.mlp_hyper_connection = GatedResidual(','sample_hidden_states, _ = final_mixer.combine_and_mix(')])
    add('qwen4','QSA.indexer_ring','_update_and_compress -> compression kernel -> ring store -> selector',
        ['logical positions, request mapping and compressed slots valid','raw ring doubles as compressor state; rotary positions may share its allocation','PCP source row map and MTP selection reuse require separate owners'],
        'compressed normalized keys, updated raw ring, selected group indices',
        'current projected keys plus previous same-request partial group',
        ['compression reads older ring positions before overwrite','indexer selection reads compressed keys','QSA attention consumes selected groups and main KV'],
        'Fresh zero-context chunk uses current inputs; cross-chunk group intentionally reads the ring. State names do not imply different allocations.',
        'See state-lifetime audit: current FullAttention/Mamba reset is not a QSA reset adapter. Preserve exact view/storage and request-block ownership evidence.',
        [('vllm_ascend/models/qwen4_exp/qsa.py','def _update_and_compress(','raw_key_cache = self.raw_key_cache.key_cache'),
         ('vllm_ascend/ops/triton/qwen4_exp/qsa.py','use_raw = position >= chunk_start_position','mask=valid_row & ~use_raw & valid_compressor_state_block'),
         ('vllm/models/qwen4_exp/common/qsa_indexer.py','return self.kv_cache[..., : self.key_head_size]','return self.kv_cache[..., self.rope_position_offset :].view(torch.int64)')])
    add('026','logits.vocabulary_shards','LogitsProcessor.forward -> lm_head.quant_method.apply -> gather and trim',
        ['logits_as_input bypasses head','actual gather owner and vocabulary padding','TP/PP rank and request output-row mapping'],
        'gathered logits or None on non-destination worker',
        'lm_head local vocabulary shard and hidden states',
        ['gather/trim/scale','sampler and logprob output'],
        'LM-head row faults follow vocabulary ownership; non-owner worker must confirm no mutation, not invent local writes.',
        'Changed weight bytes and derived copies restored; private logits discarded; new request verifies service.',
        [('vllm/model_executor/layers/logits_processor.py','lm_head.quant_method.apply','logits = logits[..., : self.org_vocab_size]')])
    add('026','MoE.router_dispatch_combine','Qwen3NextSparseMoeBlock -> selected quant_method.apply -> select_experts -> dispatch/combine',
        ['not selected by the current dense qwen3_5_text config',
         'internal router receives hidden_states; external router receives gate scores',
         'actual quant_method, MC2 v1/v2, all-gather or all-to-all chooses concrete entry; SP chunk/gather changes row owners'],
        'routed/shared expert output restored to original token shape',
        'gate scores -> topk weights and expert IDs',
        ['dispatcher routing metadata','expert GEMMs','combine with corresponding metadata','SP gather and original-shape restore'],
        'Noise before expert selection differs from post-MLP contribution loss. Combine row ownership cannot be inferred from equal shapes.',
        'Routing buffers end after matching combine; async operations settle; expert and derived weights restore exactly. Actual groups required before any mutation.',
        [('vllm/model_executor/models/qwen3_next.py','router_logits=hidden_states','router_logits, _ = self.gate(hidden_states)'),
         ('vllm_ascend/ops/fused_moe/fused_moe.py','topk_weights, topk_ids = select_experts('),
         ('vllm_ascend/ops/fused_moe/token_dispatcher.py','torch_npu.npu_moe_distribute_dispatch_v2','torch_npu.npu_moe_distribute_combine_v2')])
    result=dict(schema='p3.reviewed-component-protocols.v1.2',entries=rows,
        status='SOURCE_PROTOCOLS_REVIEWED_FOR_LISTED_BRANCHES',
        state_lifetime_evidence='p3-state-lifetime-audit-20261210.json',
        runtime_requirements=['Resolve actual callable/branch and all process groups before arm',
            'QSA/HC/MoE adapter implementation is M3; source review does not grant runtime support',
            'GDN opaque kernel initialization is not a byte-clear proof; use reviewed pool reset or whole-instance rebuild',
            'Speculative/PCP/prefix conditions outside the listed disabled/default M0 launch require separate evaluation'],
        qualification_granted=False)
    (DOC/'p3-component-specs-20261210.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(reviewed_protocols=len(rows),status=result['status'])))

if __name__=='__main__':main()
