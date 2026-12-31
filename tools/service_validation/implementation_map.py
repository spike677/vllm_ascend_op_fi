"""Versioned source locations for auditing the installed service catalogue.

This table is offline provenance. It contains no execution registry, eligibility
rules, parameter overrides, or grants. The packaged descriptors own all of those.
Keys refer to mathematical modes, including separate names for distinct sampling
algorithms. A role may point to more than one adapter. These are statically
reviewed entry points, not a list of observed calls on any given deployment.
"""
import ast
from dataclasses import dataclass
from hashlib import sha256
from zipfile import ZipFile


@dataclass(frozen=True)
class Sources:
    compute: str
    shared: str
    q4: str = ''
    v41: str = ''
    reuse: str = 'same_computation'


QUERY_READERS = {
    'q4': ('projection_plan:installed projection_plan:validate projection_binding:bind '
           'projection_binding:BoundInventory.view projection_binding:Pinned.check_live '
           'qsa_input:readers_at qsa_prebound:separate_layers projection_dispatch:selection '
           'qsa_production:QsaProduction.project qsa_production:QsaProduction.dq '
           'qsa_production:QsaProduction._spans '
           'qsa_production:QsaProduction.qmm'),
    'v41': 'v41_production:V41Production.dq v41_production:V41Production.qmm',
}


# A function can support several modes. Contract version, gain and invariants
# come from describe(), not from the presence or name of that function.
def locations():
    linear=('projection_events:encode projection_events:ProductionStep.consume')
    q, v = QUERY_READERS['q4'], QUERY_READERS['v41']
    grouped='expert_packets:RoutedBatch.encode projection_grouped:ScaleRead.invoke'
    persistent=('projection_snapshots:SnapshotSet.measure projection_snapshots:SnapshotSet.capture '
                'projection_snapshots:SnapshotSet.install projection_snapshots:SnapshotSet.restore '
                'projection:PersistentOperands.before_write projection:PersistentOperands.verify_undo')
    state_q='qsa_state:MainWrite.__init__ qsa_cache:QsaCache.read'
    state_v='swa_write:JointWrite.__init__ v41_cache:JointReader.consume'
    norm=Sources('position_ops:normalized_operand','prepared_text:TextOperand.normalize',
                 'prepared_text:PreparedText.read_normalized','v41_text:DecoderNorm.reader',
                 'same_computation_distinct_operands')
    position=Sources('position_ops:logical_rows','',
                     'position_ops:rotary_operand prepared_text:PreparedText.rotate',
                     'swa_map:operands v41_rotary:SWAReader.rotate','same_computation_distinct_operands')
    columns=('~ep_route:GatherRoute.scores ~ep_route:GatherRoute.selected ~ep_route:GatherRoute.dispatch_output '
             '~ep_route:GatherRoute.projection_input ~ep_route:GatherRoute.probabilities '
             '~ep_route:GatherRoute.unpermuted ~ep_route:GatherRoute.finish ~ep_route:review_routes '
             '~ep_route_call:RouteSession.bind_layers ~ep_route_call:RouteSession.selector '
             '~ep_route_call:RouteSession.before ~ep_route_call:RouteSession.after '
             '~ep_route_call:GatherEdges.bind_mlp ~ep_route_call:GatherEdges.observe '
             '~ep_route_call:GatherEdges.before_return ~ep_route_call:GatherEdges.after_return '
             '~ep_route_call:GatherEdges.reduce_tp ~ep_route_call:GatherEdges.join '
             '~ep_route_call:RouteSession.finish ~ep_route:route_packets')
    packets=(q+' ~ep_stack_call:ColumnLayerSession.gather ~ep_stack_call:ColumnLayerSession.selector '
             '~ep_temporary:PacketSession.prepare_packet ~ep_temporary:PacketSession.consume '
             '~ep_stack_call:ColumnLayerSession.after ~ep_stack_call:ColumnLayerSession.finish '
             '~ep_stack_call:review_step ~ep_stack_call:stack_packets '
             '~ep_gather_return:check_returns expert_join:packets')
    joined=('!bindings/gathered:verify_layout !bindings/gathered:joined '
            '!bindings/gathered:GatheredForward.gather !bindings/gathered:GatheredForward.record_read')
    logits='vocabulary:HeadProjection.apply vocabulary:HeadProjection.gather vocabulary_read:HeadRead.deliver'
    activation=Sources('!primitives:activation_quant projection:transform_projection',
                       linear+' '+grouped,packets,v)
    patches='visual_ops:patch_operands visual_read:PatchCall.execute visual_read:PatchCall.project visual_read:PatchCall.read'
    return {
        'weight':Sources('!primitives:offset_signed_codes !primitives:weight_requant persistent_write:Offset.target',
                         'projection:PersistentOperands.install '+persistent,q,v),
        'weight_scale':Sources('!primitives:expand_peak projection:PersistentOperands._scale_target persistent_write:linear_target',
                               'projection:PersistentOperands.install '+persistent,
                               q+' expert_w13:PairScale._scale_target',
                               v+' expert_w8:targets','same_computation_distinct_operands'),
        'saturation':Sources('!primitives:activation_quant',
                             linear+' '+grouped+' projection:transform_projection projection_events:_pair_layout',
                             packets+' projection_events:ProductionStep._saturate_prefix',v),
        'requant':activation,
        'shared_int8':Sources('!quant_squeeze:shared_codes !quant_squeeze:transform',
                              linear+' '+grouped+' expert_shared:shared_packet',packets,v),
        'requant_scale':Sources('!quant_squeeze:_encode !quant_squeeze:transform',linear+' '+grouped,packets,v),
        'previous':Sources('projection:transform_projection expert_packets:previous_call',
                           linear+' '+grouped,packets+' qsa_input:QsaInputSwap._guarded_pair',v),
        'previous_scale':Sources('scale_history:predecessor',
            'scale_history:History.plan projection_readers:PredecessorStep._deliver !quant_squeeze_join:invoke_qmm',
            'qsa_prebound:Session.prepare qsa_prebound:Session.execute scale_history:History.commit',
            '!quant_squeeze_v1:SqueezeV1.scale_read !quant_squeeze_v1:SqueezeV1._paired '
            '!quant_squeeze_v2:SqueezeV2._paired'),
        'transfer':Sources('!primitives:transfer_scale',linear+' '+grouped,packets,v+' shared_inputs:Session._scale'),
        'floor_fixed':Sources('!primitives:fixed_floor projection:transform_projection',linear+' '+grouped,packets,v),
        'split_reduce':Sources('position_ops:split_reduce '+norm.compute,norm.shared,norm.q4,norm.v41,norm.reuse),
        'input_fp16_cast':Sources('projection:linear_compute','!quant_squeeze_join:invoke_qmm',q,v),
        'early_dequant':Sources('projection:linear_compute','!quant_squeeze_join:invoke_qmm',q,v),
        'fused_cast_boundary':Sources('matmul_ops:cast_boundary matmul_ops:fused_cast projection:linear_compute',
                                      '!quant_squeeze_join:invoke_qmm !bindings/projections:Projections.projection_hooks',q,v),
        'offset_wraparound':Sources('position_ops:offset_rows '+position.compute,position.shared,position.q4,position.v41,position.reuse),
        'fp16_overflow':Sources('nonfinite_ops:natural_overflow nonfinite_ops:substitute nonfinite_ops:confirm','',
                                'nonfinite_head:NonfiniteRead.deliver nonfinite_head:NonfiniteRead.review',
                                'nonfinite_call:SharedRead.qmm nonfinite_call:SharedRead.add',
                                'same_computation_distinct_operands'),
        'paged_blocksize_tiling':Sources('!bindings/tiling:decode !bindings/tiling:repage !bindings/tiling:compare',
                                        '!bindings/tiling:history !bindings/tiling:forward !bindings/tiling:consume'),
        'query_shape_tiling':Sources('!bindings/tiling:prefill !bindings/tiling:compare',
                                     '!bindings/tiling:history !bindings/tiling:forward !bindings/tiling:consume'),
        'norm_output':Sources('!primitives:norm_output '+norm.compute,norm.shared,norm.q4,norm.v41,norm.reuse),
        'variance_over':norm,'variance_under':norm,'previous_position':position,'position_clip':position,
        'key_post_int4':Sources('!primitives:key_quant','',state_q,state_v,'same_computation_distinct_operands'),
        'misdirect_kv':Sources('kv_address:adjacent_write','',
                               'qsa_state:MainWrite.route_pair qsa_state:MainWrite.seed '+state_q,
                               'swa_write:JointWrite.route_joint swa_write:JointWrite.seed '+state_v,
                               'same_computation_distinct_operands'),
        'misdirect_k':Sources('','',state_q,state_v,'independent'),
        'tail_column':Sources('tail:TailLease.__init__ tail:TailLease.call','',state_q,state_v,
                              'same_computation_distinct_operands'),
        'alias_lost_update':Sources('','alias:equal_bits',
                                    'alias:private_window alias:confirm_shift gdn:Q4Alias.update',
                                    'v41_alias:AliasReader.rotate v41_alias:AliasReader.scatter '
                                    'v41_rotary:SWAReader.consume','contract_only'),
        'pcp_padding':Sources('!bindings/pcp:padding_mask !bindings/pcp:redirect',
                              '!bindings/pcp:validate !bindings/pcp:candidate !bindings/pcp:PCP.attach '
                              '!bindings/pcp:PCP.gather !bindings/pcp:PCP.restore',reuse='contract_only'),
        'mlp_rows':Sources('expert_ops:mlp_rows','mlp:MLPOperand.reader'),
        'router_round':Sources('dispatch_ops:quantize_scores','moe_call:Forward.route '
                               'moe_call:Forward.dispatch moe_call:Forward.combine',columns,joined),
        'expert_overflow':Sources('dispatch_ops:checked_dispatch dispatch_ops:overflow_weights',
                                  'moe_call:Forward.dispatch moe_call:Forward.unpermute moe_call:Forward.finalize',
                                  'dispatch_ops:active_overflow '+columns,joined),
        'gate_precision':Sources('gate_ops:reduce_gate','gate_call:GateCall.operand gate_call:GateCall.down_qmm'),
        'vocabulary_int8':Sources('vocabulary_ops:quantized_rows',
                                  'vocabulary_ops:VocabularyPatch.install vocabulary_ops:VocabularyPatch.restore '+logits),
        'reverse_bf16':Sources('reduction_ops:orders reduction_ops:reduce_vocab',
                               'reduction_read:OrderRead.compute reduction_read:OrderRead.deliver'),
        'output_inf':Sources('nonfinite_ops:substitute nonfinite_ops:confirm','',
                             'nonfinite_head:NonfiniteRead.deliver nonfinite_head:NonfiniteRead.review',
                             'nonfinite_call:SharedRead.qmm nonfinite_call:SharedRead.add',
                             'same_computation_distinct_operands'),
        'full_k_cancellation':Sources('matmul_ops:cancellation matmul_ops:cancellation_vectors',
                                      'matmul_call:OperandCall.prepare matmul_call:OperandCall.confirm',
                                      'matmul_head:RangeRead.deliver matmul_head:RangeRead.review',
                                      'matmul_v41:V41Range.project matmul_v41:V41Range.post',
                                      'same_computation_distinct_operands'),
        'repeat_counter':Sources('sampling_ops:repeat_counter','sampling_cdf:CategoricalRead.call '
                                 'sampling:Q4Sampling.consume',reuse='independent'),
        'exponential_noise':Sources('sampling_ops:scale_exponentials','sampling_noise:DivisionRead.prepare '
                                    'sampling_noise:SelectionRead.review sampling:V41Sampling.consume',reuse='independent'),
        'attention_residual':Sources('destination_ops:Captured.operand','destination_read:ResidualRead.reader',
                                     'destination:Q4Destination.attention','destination:V41Destination.attention',
                                     'same_computation_distinct_operands'),
        'first_key_mass':Sources('@attention:replay_first_key_group @attention:_online_row replay_ops:replay_row',
                                 'replay_step:ReplayStep.stage replay_step:ReplayStep.project',
                                 'replay:Q4Replay.gbsa','replay:V41Replay.mla','same_computation_distinct_operands'),
        'local_int8_sum':Sources('@collective_quant_error:quantize_dequantize tp_operand:prepare',
                                 'tp_operand:decide tp_sum:TPSum.collective tp_sum:TPSum.read'),
        'patch_input_e4m3fn':Sources('visual_ops:e4m3fn_inputs',patches,reuse='same_computation_distinct_operands'),
        'image_previous':Sources('visual_ops:previous_patches',patches,reuse='same_computation_distinct_operands'),
        'operand_quant':Sources('visual_ops:symmetric_quant',patches,reuse='independent'),
        'patch_truncate_fp16':Sources('!primitives:mantissa',patches,reuse='independent'),
        'patch_asymmetric':Sources('!vision:asymmetric_patch_padding',patches,reuse='independent'),
    }


def selection_sources(model, protocol, mode):
    """Reviewed dispatch of the installed wheel for a *specific* comparison.

    The protocol comes from the linked original selection, not a row number.
    This only narrows code comparison. No activation or grade is inferred.
    """
    queries = {'q4': {'qsa-readers', 'qsa-boundary', 'qsa-snapshots', 'q4-dp-persistent', 'q4-dp-queries'},
               'v41': {'v41-queries', 'v41-batched-queries', 'v41-snapshots'}}
    gates = {'v41-shared-snapshots', 'v41-shared-inputs', 'v41-batched-shared'}
    grouped = {'q4-grouped-activation', 'q4-grouped-scale', 'q4-w13-snapshots'}
    ep = {'q4': {'q4-ep-all', 'q4-ep-previous', 'q4-ep-stack', 'q4-ep-w13-snapshots'},
          'v41': {'v41-ep-inputs', 'v41-batched-routed'}}
    _check(model in queries and (protocol in queries[model] | ep[model] or
           protocol in (gates if model == 'v41' else grouped)), 'UNMAPPED_SELECTION')
    snapshots = protocol.endswith('-snapshots') or protocol == 'q4-dp-persistent'
    _check(snapshots == (mode in ('weight','weight_scale')), 'SELECTION_LIFETIME')
    gate = protocol in gates
    routed = protocol in ep[model]
    route_reader = routed or protocol in grouped
    w13 = route_reader and snapshots
    _check(not w13 or mode == 'weight_scale', 'UNMAPPED_PACKED_WEIGHT')
    _check(mode!='previous_scale' or model=='q4' and protocol=='qsa-readers','SELECTION_PREDECESSOR')
    _check(mode in ('weight','weight_scale','previous','transfer','previous_scale','shared_int8',
                    'saturation','requant','requant_scale','floor_fixed'), 'SELECTION_MODE')
    _check((protocol != 'q4-ep-previous' or mode == 'previous') and
           (protocol != 'q4-grouped-scale' or mode == 'transfer') and
           (protocol != 'q4-grouped-activation' or mode != 'transfer'), 'SELECTION_TASK')
    calc = locations()[mode].compute
    adapter = ['~dedicated_worker:projection_adapter']
    # These protocol receipts use the dedicated switch. A change in the
    # release conditions affects the lifecycle independently of the arithmetic.
    common = ['~dedicated:PairedControl.switch','~dedicated:PairedControl._transition',
              '~dedicated:require_releasable','~dedicated:check_recovery_group','~dedicated:release_decision']
    if snapshots:
        common += ['projection_snapshots:SnapshotSet.' + name for name in
                   ('measure','approve','capture','install','reader','restore')]
        common += ['projection:PersistentOperands.'+name for name in
                   ('before_write','verify_undo','install','restore')]
        if w13:
            calc = ('expert_encoding:scale_floats expert_encoding:peak_target '
                    'expert_encoding:scale_words expert_w13:PairScale._scale_target')
            common += ['expert_w13:PairScale.local','expert_w13:PairScale.bind_domain',
                       'expert_w13:PairScale.install','expert_w13:Journal.agree']
    elif mode == 'previous':
        calc = ('expert_packets:previous_call' if gate or route_reader
                else 'projection:transform_projection')
    elif mode == 'previous_scale':
        common += ['scale_history:History.'+k for k in ('retire','prepare','plan','commit','clear')]
    elif mode != 'transfer':
        if mode == 'shared_int8' and routed:
            calc = '!quant_squeeze:shared_codes'
            common += ['expert_shared:domains','expert_shared:shared_packet']
        elif mode=='saturation' and model=='q4' and protocol in queries[model]:
            # Reviewed separate main/index path. It calls activation_quant
            # directly and does not replay the expert's per-span transform.
            common += ['projection_events:_pair_layout','projection_events:ProductionStep._saturate_prefix']
        else:
            common.append('projection_events:encode')
            if mode=='saturation':
                common += ['projection_events:_pair_layout','projection:transform_projection']
        if route_reader:
            common += ['expert_packets:Emission.__init__','expert_packets:Emission.accept']
            if not (mode == 'shared_int8' and routed):
                common.append('expert_packets:RoutedBatch.encode')
    if protocol in queries[model]:
        adapter.append(QUERY_READERS[model])
        if protocol.startswith('q4-dp-'):
            adapter += ['qsa_replicas:Dispatch.produce','qsa_replicas:Session.prepare',
                        'qsa_replicas:runner_signature','qsa_replicas:verify_sites']
        common += ['projection_dispatch:BoundDispatch.'+k for k in ('begin','produce','consume')]
        common += ['projection_events:ProductionStep.produce','projection_events:ProductionStep.consume']
        if snapshots:
            common.append('projection_snapshots:PersistentStep._deliver')
        elif mode == 'previous_scale':
            common += ['projection_readers:PredecessorStep._deliver','!quant_squeeze_join:invoke_qmm']
            adapter += ['qsa_prebound:Session.execute','qsa_prebound:Session.prepare','quant_roles:verify_scale_edge']
        elif mode in ('previous','transfer'):
            common += ['projection_readers:ReaderStep._deliver','!quant_squeeze_join:invoke_qmm']
        else:
            common.append('projection_events:ProductionStep._deliver')
    elif gate:
        adapter += ['shared_reference:SharedReaders.matmul','shared_reference:SharedReaders.activation',
                    'shared_projection:ReadChain.matmul','shared_projection:ReadChain.activation']
        if snapshots:
            adapter += ['shared_prebound:Session.check_lease','shared_prebound:Session.commit_step']
        else:
            adapter += ['shared_inputs:Session.'+k for k in ('prepared','matmul','activation','commit_step')]
            if mode == 'transfer':
                adapter.append('shared_inputs:Session._scale')
    else:
        common.append('projection_grouped:ScaleRead.arguments')
        if not (w13 and routed):
            common.append('projection_grouped:ScaleRead.invoke')
        if not routed:
            adapter += ['expert_reads:ExpertCall.'+k for k in ('dispatched','quantized','activation','read')]
            adapter.append('expert_reads:GroupedSession.read')
        elif w13:
            adapter += ['~ep_scale:ExpertScaleSession.begin','~ep_scale:ExpertScaleSession.check_pair','~ep_scale:GatherReads.gmm']
        else:
            common += ['routed_inputs:RoutedInput.__init__','routed_inputs:RoutedInput.apply']
            if model == 'q4':
                adapter += ['~ep_temporary:PacketSession.'+k for k in ('gather','dispatch','consume')]
                if protocol == 'q4-ep-stack':
                    adapter.append('~ep_temporary:LayerSession.select')
            else:
                adapter += ['~ep_inputs:InputTrace.'+k for k in ('change','intercept','joined')]
    return calc, ' '.join(common), ' '.join(adapter)


def _check(ok,reason):
    if not ok:
        raise ValueError(reason)


# Reviewed analytical labels from the 16-way comparison. They carry no
# dispatch, eligibility, or mechanism grades. The historical primary label
# stays on the requirement even when a variant is only an output proxy.
PRIMARY = (
    ('配置和制品错误', (1,4,5,29)),
    ('数值编码与重量化', (2,9,10,11,12,15,37)),
    ('操作数精度损失', (3,14,16,32)),
    ('尺度损坏与传递错误', (21,31)),
    ('索引与映射错误', (6,8,22)),
    ('专家与路由错误', (7,13)),
    ('存储别名错误', (27,)),
    ('计算几何参数错误', (17,)),
    ('归一化计算错误', (18,30)),
    ('归约与分区错误', (19,25,28,33,35)),
    ('输入来源错误', (20,)),
    ('中间精度与溢出', (23,34,39)),
    ('采样随机性错误', (24,)),
    ('通信数据错误', (36,38)),
    ('写入目的错误', (26,40)),
    ('存储内容损坏', (41,)),
)


def reviewed_attributes():
    by_row={n:label for label,numbers in PRIMARY for n in numbers}
    _check(len(set(by_row.values()))==16 and
            sorted(n for _,numbers in PRIMARY for n in numbers)==list(range(1,42)),
            'ANALYSIS_COVERAGE')
    return by_row


# Secondary attributes describe the reviewed variant, never the whole row.
# Use explicit labels, not token matching on the public name.
SECONDARY = {
    'saturation': ('尺度损坏与传递错误',),
    'shared_int8': ('尺度损坏与传递错误',),
    'requant_scale': ('尺度损坏与传递错误',),
    'key_post_int4': ('数值编码与重量化',),
    'previous': ('索引与映射错误',),
    'image_previous': ('索引与映射错误',),
    'repeat_counter': ('索引与映射错误',),
    'reverse_bf16': ('中间精度与溢出',),
    'local_int8_sum': ('数值编码与重量化','操作数精度损失'),
    'misdirect_k': ('索引与映射错误',),
    'misdirect_kv': ('索引与映射错误',),
    'router_round': ('操作数精度损失',),
    'patch_input_e4m3fn': ('数值编码与重量化',),
}

# Scope of the audit for commands where the same spelling conceals a
# different operation, damaged object, stage or natural propagation.
REVIEW = {
    'sampling.noise_bias': {
        'q4': ('repeat_counter','3.0.0','different_cause','复用随机位置计数，保留业务位置和概率。'),
        'v41': ('exponential_noise','3.1.0','different_cause','改变真实概率除法的指数噪声除数。')},
    'kv.key_quant.int4.token_post': {
        'q4': ('key_post_int4','2.0.0','operand_binding','独立旋转后 K 的低精度表示，不改 V。'),
        'v41': ('key_post_int4','2.1.0','operand_binding','旋转后联合 KV 后缀，聚合值也可能改变。')},
    'projection.nonfinite': {
        'q4': ('output_inf','3.0.0','proxy_site','词表投影输出异常传入汇聚，内部溢出未证。'),
        'v41': ('output_inf','3.2.0','proxy_site','共享专家归约结果异常传入加法，内部溢出未证。')},
    'kv.misdirect.in_block': {
        'q4': ('misdirect_kv','3.0.0','operand_binding','共用映射的 K 和 V 同时错址，保留受控旧值。'),
        'v41': ('misdirect_kv','3.1.0','operand_binding','联合 KV 物理写错址，保留受控旧值。')},
    'kv.misdirect.previous_seed': {
        'q4': ('misdirect_k_preserve_v','2.0.0','different_write','补偿 V 后仅 K 错址。'),
        'v41': ('swap_joint_kv','2.1.0','different_write','联合 KV 双槽交换，不能证明独立 K 错址。')},
    'kv.tail_corruption': {
        'q4': ('tail_column','3.0.0','operand_binding','已发布的独立 V 各头尾列损坏，读后恢复。'),
        'v41': ('tail_column','3.1.0','operand_binding','已发布的联合 KV 尾列损坏，打分和聚合均可能受影响。')},
}


# Inputs to the semantic operation and to the selected execution site. This
# review is descriptive only. No runtime eligibility is inferred from imports,
# telemetry, the number of captured requests or a prior successful binding.
_VALID = 'valid_length'
_BOUND = 'request_boundaries'
_ID = 'request_identity'
_POS = 'position'
_MAP = 'physical_mapping'
_OWN = 'state_ownership'
INPUT_AXES = {
    _VALID:'有效长度或掩码，不保证物理连续',
    _BOUND:'本步请求区间或同一图像边界',
    _ID:'区分或跨步追踪请求归属，无需完整请求摘要',
    _POS:'逻辑位置，独立于存储偏移',
    _MAP:'实际分片、路由、页槽、别名或读者参数的映射',
    _OWN:'持久区、缓存或原址借用的所有权和代际',
}


def _needs(reason,*axes,status='reviewed'):
    return dict(required=list(axes) if axes or status!='unknown' else None,
                reason=reason,status=status)


def requirement_inputs():
    """Minimum known inputs at the original producer/consumer edge.

    Partial entries identify confirmed dependencies only. Unknown is distinct
    from a configuration review needing no per-request information.
    """
    v,b,i,p,m,s=_VALID,_BOUND,_ID,_POS,_MAP,_OWN
    return {
        1:_needs('构表时的旋转配置和缩放规则',status='configuration'),
        2:_needs('持久码、重量化参数、原分片和发布区',m,s),
        3:_needs('有效门控操作数与对应的乘法分量',v),
        4:_needs('离线校准样本分布与参数估计过程',status='configuration'),
        5:_needs('旋转维配对和实现能力',status='configuration'),
        6:_needs('有效逻辑位置及截断边界和相位表',v,p),
        7:_needs('同一派发域去重的有效路由、容量、目的顺序与合并权重',v,m),
        8:_needs('恢复索引、有效来源与本次已初始化的填充槽',v,m,s),
        9:_needs('每行有效值、码域与自身尺度，饱和不依赖跨请求分组',v),
        10:_needs('同一行离群值对量化步长和有效码域的挤压',v,m),
        11:_needs('实际重编码前的有效值、因子及量化规则',v),
        12:_needs('已知词表行及其原始可分性，历史身份不完整',m,status='partial'),
        13:_needs('参与选择的有效得分及其逻辑专家映射',v,m),
        14:_needs('旋转后的有效键、发布范围及共享读者',v,m),
        15:_needs('同批至少两个有效请求共享动态编码步长',v,b,i,m),
        16:_needs('真实卷积的有效图块、运算精度及操作数',v,m),
        17:_needs('转置卷积的空间布局与高度补边',m),
        18:_needs('真实输入、权重、稳定项、偏移和低精度归约域',v,m),
        19:_needs('同一有效行的同精度部分积和合并顺序',v),
        20:_needs('目标操作数、允许替代的来源及读者使用区间',m),
        21:_needs('持久尺度、派生副本及每个读者的实际尺度域',m,s),
        22:_needs('有效逻辑位置与实际相位查表行',v,p),
        23:_needs('缩放与加法前的有效乘积及中间表示',v),
        24:_needs('随机选择的有效行及实际噪声',v),
        25:_needs('R22 三卡及以上 ReduceScatter 的归约顺序和通信库确定性，归独立通信工具',m),
        26:_needs('注意力与残差的有效行、原目的及错误写区',v,m,s),
        27:_needs('私有布局的视图别名及同代写者和读者应共享的存储区间',m,s),
        28:_needs('有效可见键分组、统一指数标尺、分子与 sink 质量',v,m),
        29:_needs('仅有芯片条件，缺少可验证的错误关系',status='unknown'),
        30:_needs('同一有效归一化域的二阶矩及原稳定项',v),
        31:_needs('目标乘法实收的有效尺度及对应码',v,m),
        32:_needs('进入首个图块投影的有效操作数',v),
        33:_needs('同因果历史、分页宽度及真实内核结果',v,m),
        34:_needs('有效乘积、真实加数及融合转换边界',v,m),
        35:_needs('同数学输入、有效掩码、位置和实际归约分区',v,p,m),
        36:_needs('跨机器通信故障由多机工具处理',status='configuration'),
        37:_needs('可复算原舍入的有效值和不变尺度',v),
        38:_needs('各成员完整物理发送区和实际求和组，按本秩全缓冲定标',m),
        39:_needs('完整 K 的有限部分积、累加格式及抵消顺序',v),
        40:_needs('本次有效载荷、指定源槽与错误目的槽、已知旧值和写权',v,m,s),
        41:_needs('已发布物理尾列地址、原地首读和逐字节恢复',v,m,s),
    }


def _binding_inputs(model,mode):
    """Reviewed needs of the installed variant, independent of historical labels.

    Includes proof of consumption. A valid-row count used only for attribution
    must not truncate a physical operand. Scope specifics stay in selection_context.
    """
    v,b,i,p,m,s=_VALID,_BOUND,_ID,_POS,_MAP,_OWN
    q=model=='q4'
    cache=(v,b,i,p,m,s)
    return {
        'weight':_needs('有符号码偏移与错误重量化分列，按真实码域和写区核实有效读取，W4 打包码另核',v,m,s),
        'weight_scale':_needs('实际分片与派生尺度逐区恢复，核实有效读取和权重码不变',v,m,s),
        'gate_precision':_needs('有效门控切片、补齐和裁剪，对齐未改的 Up 及乘法读者',v,m),
        'pcp_padding':_needs('仅独立 PCP2 声明。汇聚后核对有效行、真实补位掩码、恢复索引首读与原址归还',v,b,m,s),
        'position_clip':_needs('有效原位置与截断后的旋转读行',v,p,m),
        'mlp_rows':_needs('依逻辑位置选择合并后的有效 MLP 行，与容量无关',v,p,m),
        'expert_overflow':_needs('真实派发域内按目的顺序仅去掉超额贡献，排除填充、共享及重复副本，计入空载侧远端工作',v,m),
        'saturation':_needs('对齐浮点源、码和尺度，核实各读者有效前缀或真实专家槽。当前 QSA 从区间取得有效前缀，算术无需请求身份',v,m),
        'shared_int8':_needs('同一步同一生产域至少两个不同有效请求，排除跨域拼接和同请求副本',v,b,i,m),
        'requant_scale':_needs('逐行放大尺度重编码，单个有效请求即可',v,m),
        'requant':_needs('按行放大浮点源，读者实收新码和原尺度',v,m),
        'vocabulary_int8':_needs('词表行所属分片写入并恢复，非属主零写，核有效投影和汇聚',v,m,s),
        'router_round':_needs('非哈希有效得分对齐选择、逻辑专家和物理回传，换序与换员分列',v,m),
        'key_post_int4':_needs('按请求和位置追踪独立 K 与未改的 V' if q else '追踪联合 KV 旋转后缀和共同读者',*cache),
        'alias_lost_update':_needs('GDN 同代解码状态槽的相邻写和读回' if q else '旋转原视图与副本、真实 scatter 和 MLA',*cache),
        'operand_quant':_needs('投影独立尺度、输入与权重及可选偏置',v,m),
        'patch_truncate_fp16':_needs('实际卷积或线性投影操作数和有效图块',v,m),
        'patch_asymmetric':_needs('图块卷积非对称补边代理，不能代证转置卷积',v,m),
        'split_reduce':_needs('实际 RMS 输入、分块均方、稳定项与权重',v,m),
        'input_fp16_cast':_needs('实际有效行、浮点权重或可解码 W8 权重及 FP16 乘积',v,m),
        'early_dequant':_needs('同一目标实际 W8A8 码与逐行逐列尺度、BF16 乘积',v,m),
        'offset_wraparound':_needs('按实际字节步长核对有符号偏移翻转与表内供体',v,p,m),
        'fp16_overflow':_needs('有限乘加输入、FP32 对照与真实 FP16 正无穷，追至输出读者',v,m),
        'fused_cast_boundary':_needs('目标层 FP32 部分积和加数、原生一致元素与相邻 BF16 编码',v,m),
        'paged_blocksize_tiling':_needs('相同逻辑历史、不同私有页宽、资格掩码与真实 FIA 首读',*cache),
        'query_shape_tiling':_needs('相同逐行因果前缀、连续查询分段和真实 FIA 首读',*cache),
        'norm_output':_needs('归一化输出与对应投影的有效行',v,m),
        'reverse_bf16':_needs('同一行同一组 BF16 部分积正逆序与分片汇聚，分段偏差另计',v,m),
        'previous':_needs('同一步同序列相邻有效前驱和末行，路由后须同逻辑专家，核原址、旁读及归还',v,b,m,s),
        'image_previous':_needs('同一图像域内的有效图块前驱',v,b,m),
        'previous_position':_needs('按逻辑位置改读相位，不要求本步有前一行',v,p,m),
        'output_inf':(_needs('有效词表投影本地首列及汇聚后的全局列',v,m) if q else
                      _needs('有效序列尾行的共享专家归约结果及加法读者',v,b,m)),
        'repeat_counter':_needs('同一请求代际和种子、两个不同有效原位置及实际采样状态槽',v,i,p,m,s),
        'exponential_noise':_needs('实际随机行的指数除数和最终选择，排除丢弃和贪心行',v,m),
        'attention_residual':_needs('同 token 私有残差实参、未写区和 HC 首读，不能代证内核写错址',v,m),
        'first_key_mass':_needs('按请求核可见键顺序、页槽与首个可重放行，只重复键质量，sink 计一次',*cache),
        'variance_over':_needs('有效归一化行的二阶矩上调和实际读者，保留原稳定项',v,m),
        'variance_under':_needs('有效归一化行的二阶矩下调和实际读者，保留原稳定项',v,m),
        'previous_scale':_needs('主读者借用同请求同代相邻位置原尺度。旁读、原码、权重和补齐不变',v,b,i,p,m,s),
        'transfer':_needs('只改目标读者乘数，码、生产尺度及其它读者保持',v,m),
        'patch_input_e4m3fn':_needs('图块有效输入与实际投影边界',v,m),
        'floor_fixed':_needs('固定尺度和有效输入，核原编码与向下取整后的实际读取',v,m),
        'local_int8_sum':_needs('按 TP 数据 SUM 物理发送区定标，排除控制 MAX 和 RS。副本路径含补位，旧单组路径拒绝补位，均以有效行核业务首读',v,m),
        'full_k_cancellation':_needs('完整 K 和有效行、分片容量及'+('词表汇聚' if q else '投影归约与 HC 首读'),v,m),
        'misdirect_kv':_needs('同一请求与页内槽归属，保留受控旧值并追踪后续真实消费',*cache),
        'misdirect_k':_needs('补偿 V 后独立 K 错写' if q else '联合 KV 双槽交换',*cache),
        'tail_column':_needs('发布后与首读前核尾列物理写区和正确写入值，读后恢复',*cache),
    }[mode]


# Only the choices needing a distinction are reviewed here. The actual gains,
# versions and selectors always come from the installed contracts.
_ALTERNATIVES = {
    'expert_overflow': ('mlp_rows','different_cause'),
    'norm_output': ('split_reduce','different_cause'),
    'image_previous': ('previous','different_operand'),
    'variance_under': ('variance_over','parameter_direction'),
    'misdirect_k': ('misdirect_kv','compatibility_variant'),
    'previous_scale': ('transfer','different_cause'),
}


def _entry(model,desc):
    from dcatpfi_tools.b3_public_names import service_public_names
    from fault_injection.b3.service_catalogue import CONTRACTS,model_contract,describe
    public=desc['public']
    registered=service_public_names()[public]
    _check(registered['internal_name']==desc['name'] and desc['row'] in registered['source_rows'],
           'ENTRY_BINDING')
    spec=model_contract(CONTRACTS[desc['name']],model)
    _check(type(spec.gain) is type(desc['gain']) and spec.gain==desc['gain'],'ENTRY_QUANT_RELATION')
    from fault_injection.b3.service_catalogue import PCP_NAME
    if desc['name']==PCP_NAME:
        # The topology-specific reader is independent of the normal residual edge.
        from fault_injection.b3.bindings.registry import REGISTRY
        readers=[edge.reader for edge in REGISTRY if edge.role==spec.role.key
                 and edge.scope=='runner' and 'pcp_restore' in edge.names]
        _check(desc['mode']=='pcp_padding' and readers==[desc['consumer']],'ENTRY_READER')
    else:
        _check(desc['consumer']==spec.role.reader(model),'ENTRY_READER')
    _check(desc['restore']==describe(desc['name'],model)['restore'],'ENTRY_RECOVERY')
    mode=desc['mode']
    preferred,kind=_ALTERNATIVES.get(mode,(mode,'default_candidate'))
    info=dict(selection=kind,preferred_mode=preferred,
              parameter=dict(type=type(spec.gain).__name__,value=spec.gain,
                             exposed_values=[spec.gain],user_override=False),
              historical_names=list(registered['b2_old_names']),historical_names_scope='provenance_only',
              timing=desc['timing'],restore=desc['restore'],reader=desc['consumer'],
              observed_reader=None,default_scope='all_applicable_positions',authorized_scope=None)
    if mode in ('input_fp16_cast','early_dequant','fused_cast_boundary'):
        info['default_scope']='single_declared_linear'
    if spec.role.key=='projection':
        from fault_injection.b3.service_quant_roles import semantics
        edge=semantics(desc['name'])
        info.update(encoding_bits=edge['encoding_bits'],trigger=edge['trigger'],limit=edge['limit'])
    if mode in ('repeat_counter','exponential_noise'):
        from dcatpfi_tools.b3_public_names import service_commands,sampling_public
        commands=service_commands()
        command=sampling_public(model)
        _check(commands[command]['internal_name']==desc['name'] and
               all(desc[k]==v for k,v in commands[command]['sampling'].items()),'ENTRY_SAMPLER')
        info.update(selection='default_candidate' if commands[command]['default'] else 'different_cause',
                    preferred_mode='exponential_noise',explicit_command=command,
                    compatibility_name=public,alias_enable=commands[public]['alias_of'],
                    automatic_substitution=False)
    if mode in ('variance_over','variance_under'):
        info.update(parameter_axis='second_moment_multiplier',change_required='merge_direction_options')
    return info


def entry_index(model,records,rows):
    """Review defaults without dispatching one, or interpreting old names as CLI aliases."""
    from dcatpfi_tools.b3_public_names import RESIDENT_CODES,resident_entry
    from fault_injection.b3.service_quant_roles import semantics
    from fault_injection.b3.service_reader_bindings import grouped_readers
    by_row={r['row']:[] for r in rows}
    names=set()
    def register(name):
        _check(type(name) is str and name and name.casefold() not in names,'ENTRY_ALIAS_CONFLICT')
        names.add(name.casefold())
    for rec in records:
        register(rec['public'])
        for alias in rec['entry']['historical_names']:
            register(alias)
        by_row[rec['row']].append(rec)
    result={}
    for row in rows:
        n=row['row']
        options=by_row[n]
        if not options:
            _check(row.get('scope_note'),'ENTRY_MISSING_REASON')
            result[str(n)]=dict(candidate_default=None,commands={},reason=row['scope_note'])
            continue
        preferred={v['entry']['preferred_mode'] for v in options}
        _check(len(preferred)==1,'ENTRY_DEFAULT_CONFLICT')
        mode=preferred.pop()
        defaults=[v for v in options if v['primitive']==mode]
        current={v['public']:dict(internal=v['internal'],primitive_id=v['primitive_id'],
                    mode=v['primitive'],semantic_version=v['semantic_version'],
                    gain=v['entry']['parameter']['value']) for v in options}
        if mode=='exponential_noise':
            _check(len(options)==1 and len(defaults)==int(model=='v41'),'ENTRY_SAMPLER')
            ref=options[0]
            entry=ref['entry']
            command=entry['explicit_command']
            register(command)
            item=dict(candidate_default=command if defaults else None,preferred_mode=mode,
                      commands={command:current[ref['public']]},compatibility_name=entry['compatibility_name'],
                      alias_enable=entry['alias_enable'],alias_can_enable=command==entry['alias_enable'],
                      current_primitive=ref['primitive_id'],current_version=ref['semantic_version'],
                      current_parameter=entry['parameter'],
                      reason=('分类采样缺少指数除数。要复用计数器请显式选择 '+command if not defaults else
                              '指数噪声须有实际随机采样除法及最终选择。'),
                      automatic_substitution=False)
        else:
            _check(len(defaults)==1,'ENTRY_DEFAULT_MISSING')
            ref=defaults[0]
            item=dict(candidate_default=ref['public'],preferred_mode=mode,commands=current,
                      primitive_id=ref['primitive_id'],semantic_version=ref['semantic_version'],
                      parameter=ref['entry']['parameter'])
        if mode=='weight' and model=='q4':
            public,binding=resident_entry(RESIDENT_CODES)
            register(public)
            packed=semantics(binding['internal_name'])
            _check(binding['source_rows']==[n] and packed['primitive']==item['primitive_id'],
                   'ENTRY_PACKED_SCOPE')
            item['dedicated_binding']=dict(public=public,task=RESIDENT_CODES,operation=packed,
                readers_per_layer=grouped_readers([True]),scope='all_routed_w4_only',recovery='RESTART_REQUIRED',
                inherits_default_authority=False)
        item['scope_note']=row.get('scope_note')
        result[str(n)]=item
    return result


def check_paired_entries(data,commands,entries):
    """Compare a literal export to the active task in the same installed environment."""
    from dcatpfi_tools import service_paired_commands as paired
    from dcatpfi_tools.b3_public_names import RESIDENT_CODES,RESIDENT_SCALES
    from .paired_commands import actions
    actions(data,commands)
    task=commands[0]['task']
    resident=task if task in (RESIDENT_CODES,RESIDENT_SCALES) else None
    expected=paired.records({c['public'] for c in commands},resident_task=resident)
    _check(descriptor_digest(commands)==descriptor_digest(expected),'ENTRY_EXPORTED_TASK_DRIFT')
    for command in commands:
        op=command['operation']
        views=[entries[str(n)] for n in command['rows']]
        if task==RESIDENT_CODES:
            view,=views
            packed=view['dedicated_binding']
            _check(command['public']==packed['public'] and command['recovery']==packed['recovery']
                   and descriptor_digest(op['calculation'])==descriptor_digest(packed['operation']),
                   'ENTRY_PACKED_DRIFT')
        else:
            matches=[v['commands'][command['public']] for v in views if command['public'] in v['commands']]
            resolved=dict(internal=command['internal'],**{k:op[k] for k in
                          ('primitive_id','semantic_version','mode','gain')})
            _check(len(matches)==1 and descriptor_digest(matches[0])==descriptor_digest(resolved),
                   'ENTRY_EXPORT_IDENTITY')
    return len(commands)


def analysis(model,desc):
    from fault_injection.b3.service_catalogue import variant
    identity=variant(desc['name'],model)
    _check(all(desc.get(k)==v for k,v in identity.items()),'VARIANT_DRIFT')
    labels=reviewed_attributes()
    categories=[labels[desc['row']],*SECONDARY.get(desc['mode'],())]
    _check(len(set(categories))==len(categories) and set(categories)<=set(labels.values()),
           'ATTRIBUTE_DRIFT')
    info=dict(title=desc['title'],fidelity=desc['fidelity'],attributes=categories,primitive_id=identity['primitive_id'],entry=_entry(model,desc),
              binding_inputs=_binding_inputs(model,desc['mode']))
    if desc['public'] in REVIEW:
        primitive,version,scope,reason=REVIEW[desc['public']][model]
        _check((primitive,version)==(identity['primitive_id'],identity['semantic_version']),
               'VARIANT_REVIEW_REQUIRED')
        info.update(difference=scope,reason=reason)
    return info


def _path(stem):
    if stem.startswith('~'):
        return 'dcatpfi_tools/service_'+stem[1:]+'.py'
    if stem.startswith('@'):
        return 'fault_injection/engines/'+stem[1:]+'.py'
    return 'fault_injection/b3/'+(stem[1:] if stem.startswith('!') else 'service_'+stem)+'.py'


def _symbol(tree,qualname):
    for part in qualname.split('.'):
        matches=[x for x in tree.body if isinstance(x,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))
                 and x.name==part]
        _check(len(matches)==1, 'AMBIGUOUS_OR_ABSENT:'+qualname)
        tree=matches[0]
    _check(isinstance(tree,(ast.FunctionDef,ast.AsyncFunctionDef)), 'CALLABLE_REQUIRED:'+qualname)
    return tree


class Index:
    def __init__(self,root,archive):
        self.root,self.archive=root,archive
        self.files={}
        self.sources={}
        self.functions={}

    def module(self,path):
        if path not in self.files:
            _check(self.archive.namelist().count(path)==1,'ARCHIVE_UNIQUE:'+path)
            raw=self.archive.read(path)
            _check((self.root/path).read_bytes()==raw,'SOURCE_DRIFT:'+path)
            self.files[path]=sha256(raw).hexdigest()
            self.sources[path]=(ast.parse(raw,filename=path),raw.splitlines(keepends=True))
        return self.sources[path]

    def references(self,refs):
        keys=[]
        for ref in refs.split():
            stem,qualname=ref.split(':')
            path=_path(stem)
            key=path[:-3].replace('/','.')+'.'+qualname
            if key not in self.functions:
                tree,lines=self.module(path)
                node=_symbol(tree,qualname)
                start=min([node.lineno]+[d.lineno for d in node.decorator_list])
                part=b''.join(lines[start-1:node.end_lineno])
                self.functions[key]=dict(file=path,first=start,last=node.end_lineno,
                                         sha256=sha256(part).hexdigest())
            keys.append(key)
        _check(len(keys)==len(set(keys)),'DUPLICATE_LOCATION')
        return keys


def source_map(root,wheel,build,installed,bundle):
    """Link source of the reviewed release. This does not re-grade past binaries."""
    _check(wheel.name==build['wheel'] and build['clean_builds']==2 and
           sha256(wheel.read_bytes()).hexdigest()==build['sha256']==installed['installed_sha256']
           and build['commit']==installed['commit'] and installed['isolated'] is True
           and not installed['pythonpath'] and not installed['qualification_granted']
           and not bundle['qualification_granted'],'INSTALL_IDENTITY')
    from .contract_trace import product
    _check(set(bundle['scope_by_model'])=={'q4','v41'},'BOTH_MODELS_REQUIRED')
    current=product()
    plans=locations()
    used=set()
    by_model={}
    entries={}
    with ZipFile(wheel) as release:
        trace=Index(root,release)
        for path in ('fault_injection/b3/service_catalogue.py','fault_injection/b3/service_reader_bindings.py',
                     'dcatpfi_tools/b3_public_names.py'):
            trace.module(path)
        for path in ('fault_injection/b3/projection_targets.json',):
            _check(release.namelist().count(path)==1 and release.read(path)==(root/path).read_bytes(),
                   'MANIFEST_DRIFT')
            trace.files[path]=sha256(release.read(path)).hexdigest()
        for model,group in bundle['scope_by_model'].items():
            _check(model in ('q4','v41'),'MODEL')
            records=[]
            _check([r['row'] for r in group['rows']]==list(range(1,42)),'ROW_SET')
            for row in group['rows']:
                for public,desc in row['current_descriptors'].items():
                    _check(desc==current[model][desc['name']],'DESCRIPTOR_DRIFT')
                    mode=desc['mode']
                    _check(mode in plans and desc['row']==row['row'] and public==desc['public'],
                           'MODE_NOT_REVIEWED:'+mode)
                    used.add(mode)
                    plan=plans[mode]
                    core=trace.references(plan.compute)
                    common=trace.references(plan.shared)
                    adapter=trace.references(getattr(plan,model))
                    _check((core or adapter) and (common or adapter),'EMPTY_SITE:'+mode)
                    selections = {}
                    for review in row.get('selection_reviews', []):
                        if review['public'] != public or review['protocol'] in selections:
                            continue
                        task = review['protocol']
                        compute, shared, specific = selection_sources(model,task,mode)
                        selections[task] = dict(calculation=trace.references(compute),
                            common_context=trace.references(shared),model_context=trace.references(specific))
                    records.append(dict(row=desc['row'],public=public,internal=desc['name'],
                        selection_context=selections,**analysis(model,desc),
                        semantic_version=desc['semantic_version'],primitive=mode,
                        gain=desc['gain'],gain_type=type(desc['gain']).__name__,
                        adapter=desc['adapter_version'],role=desc['consumer_role'],
                        declared_reader=desc['consumer'],reuse=plan.reuse,calculation=core,
                        common_context=common,model_context=adapter,
                        reviewed_descriptor_sha256=descriptor_digest(desc),
                        historical_name_seen=public in row['installed_names'],
                        receipts_same_wheel_and_semantics=[
                            r['source'] for r in row['dedicated'] if r['artifact']==build['sha256']
                            and r['version']==desc['semantic_version'] and r['internal']==desc['name']],
                        availability='see_scope_note' if row['scope_note'] else 'reviewed_source',
                        qualification_granted=False))
            _check(len(records)==len({r['internal'] for r in records}), 'DUPLICATE_VARIANT')
            _check({r['internal'] for r in records}==current[model].keys(),'MISSING_VARIANT')
            entries[model]=entry_index(model,records,group['rows'])
            by_model[model]=records
        _check(used==plans.keys(), 'STALE_LOCATIONS')
    inputs=requirement_inputs()
    _check(set(inputs)==set(reviewed_attributes()),'INPUT_COVERAGE')
    return dict(scope='static_review_of_packaged_sources',commit=build['commit'],
                input_axes=dict(INPUT_AXES),
                requirement_inputs={str(k):v for k,v in inputs.items()},
                requirement_attributes={str(k):v for k,v in reviewed_attributes().items()},
                wheel=build['sha256'],installed_code=installed['implementation'],modules=trace.files,
                functions=trace.functions,by_model=by_model,entry_review=entries,
                qualification_granted=False)


def descriptor_digest(descriptor):
    import json
    return sha256(json.dumps(descriptor,sort_keys=True,separators=(',',':')).encode()).hexdigest()
