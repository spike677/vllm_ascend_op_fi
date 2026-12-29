"""Method-level evidence. Source bytes alone never select a runtime branch."""
import ast
from dataclasses import dataclass
import inspect
import textwrap
from functools import lru_cache


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Interface:
    """Leading positional fields and required producer/consumer edges in one method.

    A call pattern may name a callee or include its argument expressions.
    Unrelated statements and source locations are deliberately outside the contract.
    """
    fields: tuple
    calls: tuple
    keywords: tuple = ()
    asynchronous: bool = False
    result: str | None = None
    layout: tuple = ()

    def signature(self, fn):
        sig = inspect.signature(fn)
        marker = object()
        try:
            bound = sig.bind(*([marker] * len(self.fields)),
                             **dict.fromkeys(self.keywords, marker))
        except TypeError as exc:
            raise ValueError('METHOD_SIGNATURE') from exc
        check(inspect.iscoroutinefunction(fn) is self.asynchronous and
              all(bound.arguments.get(k) is marker for k in self.fields + self.keywords),
              'METHOD_SIGNATURE')

    def review(self, node):
        check(isinstance(node, ast.AsyncFunctionDef if self.asynchronous else ast.FunctionDef), 'METHOD_TYPE')
        args = node.args
        positional = args.posonlyargs + args.args
        check(tuple(arg.arg for arg in positional[:len(self.fields)]) == self.fields
              and len(positional) - len(args.defaults) <= len(self.fields)
              and set(self.keywords) <= {a.arg for a in args.kwonlyargs + args.args}
              and all(default is not None or arg.arg in self.keywords
                      for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True)),
              'METHOD_SIGNATURE')
        calls, returns, writes = [], [], []

        class Calls(ast.NodeVisitor):
            def visit_Assign(self, assign):
                writes.append(assign)
                self.generic_visit(assign)

            def visit_Call(self, call):
                calls.append(call)
                self.generic_visit(call)

            def visit_Return(self, child):
                returns.append(child.value)
                self.generic_visit(child)

            def visit_FunctionDef(self, child):
                pass  # A nested declaration does not establish consumption.

            visit_AsyncFunctionDef = visit_Lambda = visit_ClassDef = visit_FunctionDef

            def visit_If(self, child):
                if isinstance(child.test, ast.Constant):
                    for stmt in child.body if child.test.value else child.orelse:
                        self.visit(stmt)
                else:
                    self.generic_visit(child)

        visitor = Calls()
        for stmt in node.body:
            visitor.visit(stmt)
            if isinstance(stmt, (ast.Return, ast.Raise)):
                break
        if self.result:
            shape = ast.dump(ast.parse(self.result, mode='eval').body)
            check(returns and all(r is not None and ast.dump(r) == shape for r in returns),
                  'METHOD_RESULT:' + node.name)
        for binding in self.layout:
            expected, = ast.parse(binding).body
            key, = expected.targets
            assignments = [a for a in writes if any(ast.dump(t) == ast.dump(key) for t in a.targets)]
            check(len(assignments) == 1 and ast.dump(assignments[0]) == ast.dump(expected),
                  'METHOD_LAYOUT:' + ast.unparse(key))
        for pattern in self.calls:
            expr = ast.parse(pattern, mode='eval').body
            exact = isinstance(expr, ast.Call)
            name = ast.unparse(expr.func if exact else expr)
            matched = [c for c in calls if ast.unparse(c.func) == name]
            check(matched and (not exact or any(ast.dump(c) == ast.dump(expr) for c in matched)),
                  'METHOD_CONSUMER:' + name)
        return self


def edge(fields, *calls, keywords='', result=None, layout=()):
    return Interface(tuple(fields.split()), calls, tuple(keywords.split()), result=result, layout=layout)


# Keys describe the effective Python method, including its declaring class.
# Runtime binding separately checks the actual receiver and library registration.
EDGES = {
    'NPUModelRunner._build_decoder_replay_metadata': edge('self kept_lens',
        'gather_replay_batch(original.query_start_loc[:num_reqs + 1], '
        'self._decoder_replay_dropped_before.gpu[:num_reqs + 1], original.seq_lens[:num_reqs], '
        'self.replay_start.gpu[:num_reqs], original.positions, source_slots, self._decoder_replay_rows, '
        'self._decoder_replay_offsets.gpu, self._decoder_replay_positions, slots, '
        'self._decoder_replay_start, num_tokens, layers.window)'),
    'DecoderReplayState._gather': edge('self inputs',
        'gather_replay_batch(batch.query_start_loc[:batch.num_reqs + 1], '
        'self.dropped_before.gpu[:batch.num_reqs + 1], batch.seq_lens, inputs.encoder_replay_start, '
        'batch.positions, source_slots, self.rows, self.offsets, self.positions, self.slots, '
        'self.replay_start, self.num_tokens, self.layers.window, warmup=warmup)', keywords='warmup'),
    'DecoderReplayState._prepare_compact_replay': edge('self inputs plan', 'self._gather(plan.replay_inputs)'),
    'AscendDecoderReplayLayers.__call__': edge('self', 'self.run_layers(*replay_states)',
        'output.index_copy_(0, rows[:self.num_actual_rows], row_output[:self.num_actual_rows])'),
    'gather_replay_batch': edge(
        'query_start_loc dropped_before seq_lens encoder_replay_start positions slot_mappings '
        'rows_out query_start_loc_out positions_out slot_mappings_out replay_start_out num_tokens_padded window',
        '_gather_replay_batch_kernel.run(query_start_loc, dropped_before, seq_lens, encoder_replay_start, '
        'positions, slot_mappings, slot_mappings.stride(0), rows_out, query_start_loc_out, positions_out, '
        'slot_mappings_out, slot_mappings_out.stride(0), replay_start_out, num_tokens_padded, WINDOW=window, '
        'NUM_GROUPS=slot_mappings.shape[0], BLOCK=REPLAY_BLOCK_SIZE, grid=(query_start_loc.numel() - 1,), '
        'warmup=warmup)', keywords='warmup'),
    'EngineCore.collective_rpc': edge('self method timeout args kwargs',
        result='self.model_executor.collective_rpc(method, timeout, args, kwargs)'),
    'EngineCore.reset_prefix_cache': edge('self reset_running_requests reset_connector',
        result='self.scheduler.reset_prefix_cache(reset_running_requests, reset_connector)'),
    'EngineCore.reset_encoder_cache': edge('self','self.scheduler.reset_encoder_cache()',
                                           'self.model_executor.reset_encoder_cache()'),
    'EngineCore.is_scheduler_paused': edge('self', result='self.scheduler.pause_state != PauseState.UNPAUSED'),
    'EngineCoreProc.is_running': edge('self', result='self.shutdown_state == EngineShutdownState.RUNNING'),
    'EngineCoreProc.has_work': edge('self','self.scheduler.has_requests()'),
    'EngineCoreProc.pause_scheduler': edge('self mode clear_cache','self.scheduler.set_pause_state'),
    'EngineCore.resume_scheduler': edge('self','self.scheduler.set_pause_state(PauseState.UNPAUSED)'),
    'EngineCoreProc.resume_scheduler': edge('self','super().resume_scheduler()'),
    'DPEngineCoreProc.resume_scheduler': edge('self','super().resume_scheduler()'),
    'EngineCoreProc.pause_generation': edge('self mode clear_cache', 'self.pause_scheduler(mode, clear_cache)'),
    'AsyncMPClient.call_utility_all_async': Interface(('self','method'), (), asynchronous=True,
        result='await asyncio.gather(*[self._call_utility_async(method, *args, engine=engine) for engine in self.core_engines])'),
    'DeepseekV41DecoderLayer.forward': edge('self positions hidden_states pre_mix llama_4_scaling input_ids',
        'self.input_layernorm(x)', 'self.self_attn(positions, x, llama_4_scaling)',
        'self.hc_post(x, residual, attn_post, attn_comb)', 'self.mlp'),
    'DeepseekV41Attention.forward': edge('self positions hidden_states llama_4_scaling',
        'torch.ops.vllm.dsa_v41_forward(hidden_states, output, self.v41_layer_name)'),
    'DeepseekV41MoE.forward': edge('self hidden_states input_ids hidden_states_fp32 already_sequence_parallel',
        'self.experts'),
    'DeepseekV41DecoderLayer.hc_post': edge('self x residual post comb',
        'torch.ops._C_ascend.npu_hc_post(x.unsqueeze(0), residual.unsqueeze(0), post.unsqueeze(0), comb.unsqueeze(0))'),
    'AscendDSAV41Impl.forward': edge('self attn positions hidden_states output',
        'self._prepare_inputs_and_caches(attn, hidden_states, metadata, forward_context.attn_metadata)',
        'self._forward_attention(attn, q, metadata, compressed_indices)', 'self._project_output'),
    'AscendDSAV41Impl._prepare_inputs_and_caches': edge('self attn hidden_states metadata metadata_by_prefix',
        'self._preprocess'),
    'AscendDSAV41Impl._project_output': edge('self attn output hidden_states metadata',
        'attn.dsa_attn.dsa_attn.impl._forward_o_proj(padded, projected)', keywords='projected'),
    'AscendDSAV41Impl._forward_attention': edge('self attn q metadata compressed_indices',
        'torch.ops._C_ascend.npu_sparse_flash_mla'),
    'AscendDSAImpl._forward_o_proj': edge('self o_proj_input output', 'self.wo_b(o_proj_input)'),
    'AscendUnquantizedLinearMethod.apply': edge('self layer x bias',
        'torch.ops.vllm.unquantized_gemm(x, layer.weight, bias)'),
    'AscendRowParallelLinear.forward': edge('self input_', 'super().forward'),
    'AscendSharedExperts._run_a8_int_mlp': edge('self submitted_gate_up milestones',
        'torch.ops._C_ascend.npu_dequant_swiglu_quant', 'torch_npu.npu_quant_matmul'),
    'AscendSharedExperts._finish_linear_wrapped_mlp': edge('self submitted_gate_up milestones',
        'self.apply_activation(submitted_gate_up.gate_up)'),
    'AscendSharedExperts._finish_shared_mlp': edge('self submitted_gate_up milestones',
        'self._finish_linear_wrapped_mlp(submitted_gate_up, milestones)',
        'self._run_a8_int_mlp(submitted_gate_up, milestones)'),
    'AscendSharedExperts.forward': edge('self prepared_input milestones defer_output_wait submitted_gate_up',
        'self._finish_shared_mlp(submitted_gate_up, milestones)'),
    'AscendMoERunner.forward': edge('self hidden_states router_logits input_ids shared_experts_input',
        'self._maybe_reduce_shared_expert_output'),
    'Qwen4ExpDecoderLayer.forward': edge('self hidden_states prev_block_output prev_injection positions',
        'self.mlp', 'mlp_hc.combine_and_mix(hidden_states, attn_out, injection)',
        keywords='input_ids query_start_loc ngram_context'),
    'Qwen3NextSparseMoeBlock.forward': edge('self hidden_states already_sequence_parallel', 'self.experts'),
    'AscendGatedDeltaNetAttention.forward': edge('self hidden_states output',
        'torch.ops.vllm.qwen_gdn_attention_core_norm_with_output', 'self.out_proj'),
    'AscendGatedDeltaNetAttention._forward_core': edge('self mixed_qkv b a core_attn_out',
        'causal_conv1d_update', 'recurrent_gated_delta_rule', 'DeviceOperator.fused_gdn_gating'),
    'AscendQSAImpl.do_kv_cache_update': edge('self layer key value kv_cache slot_mapping',
        '_store_qsa_cache_rows(*key_store_args)', '_store_qsa_cache_rows(*value_store_args)',
        keywords='source_row_map', layout=('key_store_args = (key_cache, slot_mapping, key)',
                                          'value_store_args = (value_cache, slot_mapping, value)')),
    'AscendQSAImpl.forward': edge('self layer query kv_cache attn_metadata output',
        'self._dispatch_qsa(layer, query, kv_cache, attn_metadata, output, token_to_req, logical_positions, seq_lens)',
        keywords='token_to_req logical_positions seq_lens'),
    'AscendQSAImpl._dispatch_qsa': edge('self layer query kv_cache attn_metadata output token_to_req logical_positions seq_lens',
        'dispatch_qsa_attention(query[:num_tokens], key_cache, value_cache, compact_indices, '
        'attn_metadata.block_table, token_to_req[:num_tokens], logical_positions[:num_tokens], '
        'seq_lens, output[:num_tokens], request_plan)', 'qsa_gbsa_attention'),
    'AscendQwen4ExpQSAAttention._run_qsa': edge('self hidden_states positions query key value output',
        'self.impl.do_kv_cache_update(*cache_update_args)',
        layout=('cache_update_args = (self, write_key, write_value, self.kv_cache, main_metadata.slot_mapping)',)),
    'AscendQwen4ExpQSAAttention._project_qkv_gate': edge('self qkv positions',
        'self._main_fused_norm_rope_eligible(qkv, positions)', 'super()._project_qkv_gate'),
    'AscendQwen4ExpQSAAttention._main_fused_norm_rope_eligible': edge('self qkv positions',
        'use_qsa_hotpath()', 'qkv.is_contiguous()'),
    'AscendQwen4ExpQSAAttention.forward': edge('self positions hidden_states', 'self.o_proj'),
}


# Signature-specific alternatives, tied to the same receiver. Check delegated
# consumers too: a name-only match on the outer method is insufficient.
_SPLIT = {
    'DeepseekV41DecoderLayer.forward': edge('self positions hidden_states pre_mix llama_4_scaling input_ids',
        'self._prepare_attention_input(hidden_states, pre_mix)',
        'self.self_attn(positions, x, llama_4_scaling)',
        'self.self_attn(positions, x, llama_4_scaling, packed_qkv=packed_qkv)',
        'self._forward_ffn(x, hidden_states, attn_mixes, input_ids, image_token_mask)',
        keywords='mhc_state next_layer'),
    'DeepseekV41Attention.forward': edge('self positions hidden_states llama_4_scaling',
        'torch.ops.vllm.dsa_v41_forward(hidden_states, output, self.v41_layer_name)',
        'torch.ops.vllm.dsa_v41_forward(hidden_states, output, self.v41_layer_name, *packed_qkv)',
        keywords='packed_qkv'),
    'DeepseekV41MoE.forward': edge('self hidden_states input_ids already_sequence_parallel','self.experts'),
    'AscendDSAV41Impl._project_output': edge('self attn output hidden_states',
        'attn.dsa_attn.dsa_attn.impl._forward_o_proj(padded, projected)', keywords='projected'),
}
_DELEGATES = {
    '_prepare_attention_input': edge('self hidden_states pre_mix','self.input_layernorm(x)'),
    '_forward_ffn': edge('self x residual attn_mixes input_ids image_token_mask',
        'self.hc_post(x, residual, attn_mixes.post, attn_mixes.comb)',
        'self.mlp(x, input_ids=input_ids, already_sequence_parallel=self.use_sequence_parallel)'),
}


@lru_cache(maxsize=256)
def _review(fn, code, contract):
    # Cache per implementation, including a replaced code object on the same function.
    try:
        node, = ast.parse(textwrap.dedent(inspect.getsource(fn))).body
    except (TypeError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError('METHOD_SOURCE_UNAVAILABLE') from exc
    contract.review(node)


def implementation(fn):
    return getattr(fn, '__func__', fn)


def review(fn, contract):
    receiver = getattr(fn, '__self__', None)
    fn = inspect.unwrap(implementation(fn))
    key = next((k for k in _SPLIT if contract is EDGES[k]), None)
    if key:
        fields = inspect.signature(fn).parameters
        marker = {'DeepseekV41DecoderLayer.forward':'mhc_state',
                  'DeepseekV41Attention.forward':'packed_qkv'}.get(key)
        if marker and marker in fields:
            check(fields[marker].kind == inspect.Parameter.KEYWORD_ONLY
                  and fields[marker].default is None, 'METHOD_SIGNATURE')
            contract = _SPLIT[key]
            if marker == 'mhc_state':
                owner = type(receiver) if receiver is not None else getattr(
                    inspect.getmodule(fn), 'DeepseekV41DecoderLayer')
                for name, other in _DELEGATES.items():
                    member = getattr(owner, name)
                    if receiver is not None:
                        check(implementation(getattr(receiver,name)) is member, 'METHOD_DELEGATE')
                    review(member, other)
        elif (key == 'DeepseekV41MoE.forward' and 'hidden_states_fp32' not in fields
              or key == 'AscendDSAV41Impl._project_output' and 'metadata' not in fields):
            contract = _SPLIT[key]
    contract.signature(fn)
    _review(fn, getattr(fn, '__code__', None), contract)


def pin(owner, name):
    """Return a checked late lookup so rebinding cannot redirect an admitted call."""
    func = getattr(owner, name)
    receiver, fn = getattr(func, '__self__', None), implementation(func)
    code = getattr(fn, '__code__', None)
    check(callable(func), 'BRANCH_CALLABLE:' + name)

    def current():
        live = getattr(owner, name, None)
        check(implementation(live) is fn and getattr(live, '__self__', None) is receiver
              and getattr(fn, '__code__', None) is code, 'BRANCH_CALLABLE_DRIFT:' + name)
        return live
    return current


def scheduler_edges(core, client, legacy):
    """Validate the real utility transport and every effective scheduler consumer."""
    targets = dict(collective_rpc='EngineCore', reset_prefix_cache='EngineCore',
                   reset_encoder_cache='EngineCore', is_scheduler_paused='EngineCore',
                   has_work='EngineCoreProc', is_running='EngineCoreProc',
                   pause_scheduler='EngineCoreProc')
    if not legacy:
        targets['pause_generation']='EngineCoreProc'
    for name, parent in targets.items():
        contract=EDGES[parent+'.'+name]
        if name=='pause_generation' and 'reset_mm_cache' in inspect.signature(core.pause_scheduler).parameters:
            contract=edge('self mode clear_cache',
                          'self.pause_scheduler(mode, clear_cache, reset_mm_cache=mode != "keep")')
        review(getattr(core, name), contract)
    # The DP override and its super calls jointly implement the resume fence.
    for cls in core.__mro__:
        if 'resume_scheduler' in vars(cls):
            key = cls.__name__+'.resume_scheduler'
            check(key in EDGES, 'SCHEDULER_RESUME_TARGET')
            review(cls.resume_scheduler, EDGES[key])
    review(client.call_utility_all_async, EDGES['AsyncMPClient.call_utility_all_async'])
    return pin(client,'call_utility_all_async')


def method(owner, name, expected):
    """Check the endpoint selected by MRO and any implementation installed by a patch."""
    bound = getattr(owner, name, None)
    check(getattr(bound, '__self__', None) is owner and implementation(bound) is expected,
          'TEXT_METHOD_DRIFT:' + name)
    for cls in type(owner).__mro__:
        if name in vars(cls):
            contract = EDGES.get(cls.__name__ + '.' + name)
            if contract:
                review(bound, contract)
            break


def identity_guard(owner, name, base, owned):
    """Guard the actual slot, callable and underlying code, even through a stale wrapper."""
    fn = implementation(base)
    code = getattr(fn, '__code__', None)
    def verify(wrapper):
        check(getattr(owner, name, None) is wrapper and
              (owned or getattr(type(owner), name, None) is fn) and
              getattr(fn, '__code__', None) is code and
              getattr(wrapper, '__wrapped__', None) is base, 'BRANCH_CALLABLE_DRIFT:' + name)
    return verify


@lru_cache(maxsize=128)
def device_method(function, owner, variants):
    """A device-class move is valid only with its own inspected dispatch edge."""
    node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    check(isinstance(node, ast.FunctionDef), 'DEVICE_METHOD')
    a = node.args
    fields = ' '.join(v.arg for v in a.args)
    if a.kwonlyargs:
        fields += ' * ' + ' '.join(v.arg for v in a.kwonlyargs)
    if a.kwarg:
        fields += ' **' + a.kwarg.arg
    calls = {n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id
             for n in ast.walk(node) if isinstance(n,ast.Call)
             and isinstance(n.func,(ast.Attribute,ast.Name))}
    check(not a.vararg and not a.posonlyargs and
          list(inspect.signature(function).parameters) ==
          [v.arg for v in a.args+a.kwonlyargs] + ([a.kwarg.arg] if a.kwarg else []),
          'DEVICE_SIGNATURE')
    check(any(base==owner and names==fields and required==len(a.args)-len(a.defaults)
              and set(edges.split())<=calls for base,names,edges,required in variants),
          'DEVICE_EDGE:'+node.name)
    return node.name
