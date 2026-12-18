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


# A function can support several modes. Contract version, gain and invariants
# come from describe(), not from the presence or name of that function.
def locations():
    linear=('projection_events:encode projection_events:ProductionStep.consume')
    q='qsa_production:QsaProduction.dq qsa_production:QsaProduction.qmm'
    v='v41_production:V41Production.dq v41_production:V41Production.qmm'
    grouped='expert_packets:RoutedBatch.encode projection_grouped:ScaleRead.invoke'
    persistent=('projection_snapshots:SnapshotSet.measure projection_snapshots:SnapshotSet.capture '
                'projection_snapshots:SnapshotSet.install projection_snapshots:SnapshotSet.restore')
    state_q='qsa_state:MainWrite.__init__ qsa_cache:QsaCache.read'
    state_v='swa_write:JointWrite.__init__ v41_cache:JointReader.consume'
    norm=Sources('position_ops:normalized_operand','prepared_text:TextOperand.normalize',
                 'prepared_text:PreparedText.read_normalized','v41_text:DecoderNorm.reader',
                 'same_computation_distinct_operands')
    position=Sources('position_ops:logical_rows','',
                     'position_ops:rotary_operand prepared_text:PreparedText.rotate',
                     'swa_map:operands v41_rotary:SWAReader.rotate','same_computation_distinct_operands')
    logits='vocabulary:HeadProjection.apply vocabulary:HeadProjection.gather'
    activation=Sources('!primitives:activation_quant projection:transform_projection',
                       linear+' '+grouped,q,v)
    patches='visual_ops:patch_operands visual_read:PatchCall.project visual_read:PatchCall.read'
    return {
        'weight':Sources('!primitives:offset_signed_codes !primitives:weight_requant',
                         'projection:PersistentOperands.install '+persistent,q,v),
        'weight_scale':Sources('projection:PersistentOperands._scale_target',
                               'projection:PersistentOperands.install '+persistent,
                               q+' expert_w13:PairScale._scale_target',
                               v+' expert_w8:targets','same_computation_distinct_operands'),
        'saturation':activation, 'requant':activation,
        'shared_int8':Sources('!quant_squeeze:shared_codes !quant_squeeze:transform',
                              linear+' '+grouped+' expert_shared:shared_packet',q,v),
        'requant_scale':Sources('!quant_squeeze:_encode !quant_squeeze:transform',linear+' '+grouped,q,v),
        'previous':Sources('projection:transform_projection expert_packets:previous_call',
                           linear+' '+grouped,q+' qsa_input:QsaInputSwap._guarded_pair',v),
        'transfer':Sources('!primitives:transfer_scale',linear+' '+grouped,q,v+' shared_inputs:Session._scale'),
        'floor_fixed':Sources('projection:transform_projection',linear+' '+grouped,q,v),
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
                               'moe_call:Forward.dispatch moe_call:Forward.combine'),
        'expert_overflow':Sources('dispatch_ops:checked_dispatch dispatch_ops:overflow_weights',
                                  'moe_call:Forward.dispatch moe_call:Forward.unpermute moe_call:Forward.finalize'),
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


def _check(ok,reason):
    if not ok:
        raise ValueError(reason)


def _path(stem):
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
                    records.append(dict(row=desc['row'],public=public,internal=desc['name'],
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
                wheel=build['sha256'],installed_code=installed['implementation'],modules=trace.files,
                functions=trace.functions,by_model=by_model,qualification_granted=False)


def descriptor_digest(descriptor):
    import json
    return sha256(json.dumps(descriptor,sort_keys=True,separators=(',',':')).encode()).hexdigest()
