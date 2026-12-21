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
    logits='vocabulary:HeadProjection.apply vocabulary:HeadProjection.gather'
    activation=Sources('!primitives:activation_quant projection:transform_projection',
                       linear+' '+grouped,packets,v)
    patches='visual_ops:patch_operands visual_read:PatchCall.project visual_read:PatchCall.read'
    return {
        'weight':Sources('!primitives:offset_signed_codes !primitives:weight_requant persistent_write:Offset.target',
                         'projection:PersistentOperands.install '+persistent,q,v),
        'weight_scale':Sources('!primitives:expand_peak projection:PersistentOperands._scale_target persistent_write:linear_target',
                               'projection:PersistentOperands.install '+persistent,
                               q+' expert_w13:PairScale._scale_target',
                               v+' expert_w8:targets','same_computation_distinct_operands'),
        'saturation':activation, 'requant':activation,
        'shared_int8':Sources('!quant_squeeze:shared_codes !quant_squeeze:transform',
                              linear+' '+grouped+' expert_shared:shared_packet',packets,v),
        'requant_scale':Sources('!quant_squeeze:_encode !quant_squeeze:transform',linear+' '+grouped,packets,v),
        'previous':Sources('projection:transform_projection expert_packets:previous_call',
                           linear+' '+grouped,packets+' qsa_input:QsaInputSwap._guarded_pair',v),
        'transfer':Sources('!primitives:transfer_scale',linear+' '+grouped,packets,v+' shared_inputs:Session._scale'),
        'floor_fixed':Sources('!primitives:fixed_floor projection:transform_projection',linear+' '+grouped,packets,v),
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
        'mlp_rows':Sources('expert_ops:mlp_rows','mlp:MLPOperand.reader'),
        'router_round':Sources('dispatch_ops:quantize_scores','moe_call:Forward.route '
                               'moe_call:Forward.dispatch moe_call:Forward.combine',columns),
        'expert_overflow':Sources('dispatch_ops:checked_dispatch dispatch_ops:overflow_weights',
                                  'moe_call:Forward.dispatch moe_call:Forward.unpermute moe_call:Forward.finalize',
                                  'dispatch_ops:active_overflow '+columns),
        'gate_precision':Sources('gate_ops:reduce_gate','gate_call:GateCall.operand gate_call:GateCall.down_qmm'),
        'vocabulary_int8':Sources('vocabulary_ops:quantized_rows',
                                  'vocabulary_ops:VocabularyPatch.install vocabulary_ops:VocabularyPatch.restore '+logits),
        'reverse_bf16':Sources('reduction_ops:orders reduction_ops:reduce_vocab',
                               'reduction_read:OrderRead.compute reduction_read:OrderRead.gather'),
        'output_inf':Sources('nonfinite_ops:substitute nonfinite_ops:confirm','',
                             'nonfinite_head:NonfiniteRead.gather nonfinite_head:NonfiniteRead.review',
                             'nonfinite_call:SharedRead.qmm nonfinite_call:SharedRead.add',
                             'same_computation_distinct_operands'),
        'full_k_cancellation':Sources('matmul_ops:cancellation matmul_ops:cancellation_vectors',
                                      'matmul_call:OperandCall.prepare matmul_call:OperandCall.confirm',
                                      'matmul_head:RangeRead.gather matmul_head:RangeRead.review',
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
        'patch_truncate_fp16':Sources('!primitives:mantissa',patches,reuse='independent'),
        'patch_asymmetric':Sources('!vision:asymmetric_patch_padding',patches,reuse='independent'),
    }


def selection_sources(model, protocol, mode):
    """Reviewed dispatch of the installed wheel for a *specific* comparison.

    The protocol comes from the linked original selection, not a row number.
    This only narrows code comparison. No activation or grade is inferred.
    """
    queries = {'q4': {'qsa-boundary', 'qsa-snapshots', 'q4-dp-persistent', 'q4-dp-queries'},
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
    _check(mode in ('weight','weight_scale','previous','transfer','shared_int8',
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
    elif mode != 'transfer':
        if mode == 'shared_int8' and routed:
            calc = '!quant_squeeze:shared_codes'
            common += ['expert_shared:domains','expert_shared:shared_packet']
        else:
            common.append('projection_events:encode')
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
    ('配置和制品错误', (1,4,5,29,36)),
    ('数值编码与重量化', (2,9,10,11,12,37)),
    ('操作数精度损失', (3,14,16,32)),
    ('尺度损坏与传递错误', (21,31)),
    ('索引与映射错误', (6,8,22)),
    ('专家与路由错误', (7,13)),
    ('存储别名错误', (15,27)),
    ('计算几何参数错误', (17,)),
    ('归一化计算错误', (18,30)),
    ('归约与分区错误', (19,28,33,35)),
    ('输入来源错误', (20,)),
    ('中间精度与溢出', (23,34,39)),
    ('采样随机性错误', (24,)),
    ('通信数据错误', (25,38)),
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


def analysis(model,desc):
    from fault_injection.b3.service_catalogue import variant
    identity=variant(desc['name'],model)
    _check(all(desc.get(k)==v for k,v in identity.items()),'VARIANT_DRIFT')
    labels=reviewed_attributes()
    categories=[labels[desc['row']],*SECONDARY.get(desc['mode'],())]
    _check(len(set(categories))==len(categories) and set(categories)<=set(labels.values()),
           'ATTRIBUTE_DRIFT')
    info=dict(attributes=categories,primitive_id=identity['primitive_id'])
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
            by_model[model]=records
        _check(used==plans.keys(), 'STALE_LOCATIONS')
    return dict(scope='static_review_of_packaged_sources',commit=build['commit'],
                requirement_attributes={str(k):v for k,v in reviewed_attributes().items()},
                wheel=build['sha256'],installed_code=installed['implementation'],modules=trace.files,
                functions=trace.functions,by_model=by_model,qualification_granted=False)


def descriptor_digest(descriptor):
    import json
    return sha256(json.dumps(descriptor,sort_keys=True,separators=(',',':')).encode()).hexdigest()
