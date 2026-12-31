"""Explicit approved public routes. Internal recipe identities are unchanged."""
import re

PUBLIC = {'weight.requant_bias': {'internal_name': 'b3.row2.weight_requant',
                         'kind': 'library',
                         'source_rows': [2],
                         'b2_old_names': ['external.row2_faulty_requant'],
                         'group': '文本',
                         'internal_names': ['b3.row2.weight_requant']},
 'weight.sign_corruption': {'internal_name': 'b3.row2.weight_bit_corruption',
                            'kind': 'library',
                            'source_rows': [2],
                            'b2_old_names': ['external.row2_param_perturb'],
                            'group': '文本',
                            'internal_names': ['b3.row2.weight_bit_corruption']},
 'activation.swiglu_precision': {'internal_name': 'b3.row3.activation_precision',
                                 'kind': 'library',
                                 'source_rows': [3],
                                 'b2_old_names': ['3.act_fn_output_mantissa3_round'],
                                 'group': '文本',
                                 'internal_names': ['b3.row3.activation_precision']},
 'rope.position_clip': {'internal_name': 'b3.row6.position_clip',
                        'kind': 'library',
                        'source_rows': [6],
                        'b2_old_names': ['external.row6_rope_clip4096'],
                        'group': '8K',
                        'internal_names': ['b3.row6.position_clip']},
 'projection.input_attenuation': {'internal_name': 'b3.row7.projection_input_loss',
                                  'kind': 'library',
                                  'source_rows': [7],
                                  'b2_old_names': ['external.module_input_gain'],
                                  'group': '文本',
                                  'internal_names': ['b3.row7.projection_input_loss']},
 'mlp.contribution_loss': {'internal_name': 'b3.row7.mlp_contribution_loss',
                           'kind': 'library',
                           'source_rows': [7],
                           'b2_old_names': ['external.mlp_output_rows'],
                           'group': '文本',
                           'internal_names': ['b3.row7.mlp_contribution_loss']},
 'quant.saturation': {'internal_name': 'b3.row9.quant_saturation',
                      'kind': 'library',
                      'source_rows': [9],
                      'b2_old_names': ['external.quant_result_saturation'],
                      'group': '文本',
                      'internal_names': ['b3.row9.quant_saturation']},
 'quant.batch_scale_crowding': {'internal_name': 'b3.row10.batch_scale_crowding',
                                'kind': 'library',
                                'source_rows': [15],
                                'b2_old_names': ['quant.batch_shared_scale'],
                                'group': 'B8',
                                'internal_names': ['b3.row10.batch_scale_crowding']},
 'quant.scale_overestimate': {'internal_name': 'b3.row10.scale_overestimate',
                              'kind': 'library',
                              'source_rows': [10],
                              'b2_old_names': ['10.qmm_pertoken_scale_gain'],
                              'group': '文本',
                              'internal_names': ['b3.row10.scale_overestimate']},
 'quant.activation_requant': {'internal_name': 'b3.row11.activation_requant',
                              'kind': 'library',
                              'source_rows': [11],
                              'b2_old_names': ['11.faulty_requant_half'],
                              'group': '文本',
                              'internal_names': ['b3.row11.activation_requant']},
 'lm_head.vocabulary_collapse': {'internal_name': 'b3.row12.vocabulary_collapse',
                                 'kind': 'library',
                                 'source_rows': [12],
                                 'b2_old_names': ['external.row12_lm_head_weight'],
                                 'group': '文本',
                                 'internal_names': ['b3.row12.vocabulary_collapse']},
 'kv.key_quant.int4.token_post': {'internal_name': 'b3.row14.key_integer_quant.token_post',
                                  'kind': 'library',
                                  'source_rows': [14],
                                  'b2_old_names': ['external.row14_int8_token_post'],
                                  'group': '文本',
                                  'internal_names': ['b3.row14.key_integer_quant.token_post']},
 'kv.key_quant.int4.head_post': {'internal_name': 'b3.row14.key_integer_quant.head_post',
                                 'kind': 'library',
                                 'source_rows': [14],
                                 'b2_old_names': ['external.row14_int8_head_post'],
                                 'group': '文本',
                                 'internal_names': ['b3.row14.key_integer_quant.head_post']},
 'kv.key_quant.fp8_coarse.token_post': {'internal_name': 'b3.row14.key_floating_quant.token_post',
                                        'kind': 'library',
                                        'source_rows': [14],
                                        'b2_old_names': ['external.row14_fp8_token_post'],
                                        'group': '文本',
                                        'internal_names': ['b3.row14.key_floating_quant.token_post']},
 'kv.key_quant.fp8_coarse.head_post': {'internal_name': 'b3.row14.key_floating_quant.head_post',
                                       'kind': 'library',
                                       'source_rows': [14],
                                       'b2_old_names': ['external.row14_fp8_head_post'],
                                       'group': '文本',
                                       'internal_names': ['b3.row14.key_floating_quant.head_post']},
 'kv.key_quant.int4.token_pre': {'internal_name': 'b3.row14.key_integer_quant.token_pre',
                                 'kind': 'library',
                                 'source_rows': [14],
                                 'b2_old_names': ['external.row14_int8_token_pre_saturating'],
                                 'group': '文本',
                                 'internal_names': ['b3.row14.key_integer_quant.token_pre']},
 'kv.key_quant.int4.head_pre': {'internal_name': 'b3.row14.key_integer_quant.head_pre',
                                'kind': 'library',
                                'source_rows': [14],
                                'b2_old_names': ['external.row14_int8_head_pre_saturating'],
                                'group': '文本',
                                'internal_names': ['b3.row14.key_integer_quant.head_pre']},
 'kv.key_quant.fp8_coarse.token_pre': {'internal_name': 'b3.row14.key_floating_quant.token_pre',
                                       'kind': 'library',
                                       'source_rows': [14],
                                       'b2_old_names': ['external.row14_fp8_token_pre_saturating'],
                                       'group': '文本',
                                       'internal_names': ['b3.row14.key_floating_quant.token_pre']},
 'kv.key_quant.fp8_coarse.head_pre': {'internal_name': 'b3.row14.key_floating_quant.head_pre',
                                      'kind': 'library',
                                      'source_rows': [14],
                                      'b2_old_names': ['external.row14_fp8_head_pre_saturating'],
                                      'group': '文本',
                                      'internal_names': ['b3.row14.key_floating_quant.head_pre']},
 'attention.alias_write_loss': {'internal_name': 'b3.row15.alias_write_loss',
                                'kind': 'library',
                                'source_rows': [27],
                                'b2_old_names': ['15.alias_detach'],
                                'group': '文本',
                                'internal_names': ['b3.row15.alias_write_loss']},
 'vision.compute_precision': {'internal_name': 'b3.row16.visual_compute_precision',
                              'kind': 'library',
                              'source_rows': [16, 20, 32],
                              'b2_old_names': ['20.operator_input_precision_transform.to_fp16',
                                               'external.conv3d_compute_downcast',
                                               'external.conv3d_internal_recompute'],
                              'group': '视觉',
                              'internal_names': ['b3.row16.visual_compute_precision',
                                                 'b3.row32.visual_compute_precision',
                                                 'b3.row20.visual_operand_cast']},
 'vision.spatial_padding': {'internal_name': 'b3.row17.spatial_padding',
                            'kind': 'library',
                            'source_rows': [17],
                            'b2_old_names': ['17.spatial_padding'],
                            'group': '视觉',
                            'internal_names': ['b3.row17.spatial_padding']},
 'vision.output_gain': {'internal_name': 'b3.row17.visual_output_gain',
                        'kind': 'library',
                        'source_rows': [17],
                        'b2_old_names': ['external.conv3d_output_gain'],
                        'group': '视觉',
                        'internal_names': ['b3.row17.visual_output_gain']},
 'norm.output_gain': {'internal_name': 'b3.row18.norm_output',
                      'kind': 'library',
                      'source_rows': [18],
                      'b2_old_names': ['18.api_half'],
                      'group': '文本',
                      'internal_names': ['b3.row18.norm_output']},
 'lm_head.accumulation_precision': {'internal_name': 'b3.row19.accumulation_precision',
                                    'kind': 'library',
                                    'source_rows': [19],
                                    'b2_old_names': ['external.row19_bf16_reverse_splitk'],
                                    'group': '文本',
                                    'internal_names': ['b3.row19.accumulation_precision']},
 'projection.input_buffer_swap': {'internal_name': 'b3.row20.input_buffer_swap',
                                  'kind': 'library',
                                  'source_rows': [20],
                                  'b2_old_names': ['20.buffer_substitute'],
                                  'group': '文本',
                                  'internal_names': ['b3.row20.input_buffer_swap']},
 'vision.operand_quant': {'internal_name': 'b3.row20.visual_operand_quant',
                          'kind': 'library',
                          'source_rows': [20],
                          'b2_old_names': ['20.operator_input_precision_transform',
                                           '20.operator_input_precision_transform.bits2',
                                           '20.operator_input_precision_transform.bits4'],
                          'group': '视觉',
                          'internal_names': ['b3.row20.visual_operand_quant']},
 'weight.scale_corruption': {'internal_name': 'b3.row21.weight_scale_corruption',
                             'kind': 'library',
                             'source_rows': [21],
                             'b2_old_names': ['external.row21_param_perturb'],
                             'group': '文本',
                             'internal_names': ['b3.row21.weight_scale_corruption']},
 'rope.position_row_swap': {'internal_name': 'b3.row22.position_row_swap',
                            'kind': 'library',
                            'source_rows': [22],
                            'b2_old_names': ['22.wrong_row'],
                            'group': '文本',
                            'internal_names': ['b3.row22.position_row_swap']},
 'projection.nonfinite': {'internal_name': 'b3.row23.nonfinite_projection',
                          'kind': 'library',
                          'source_rows': [23],
                          'b2_old_names': ['39.output_proxy'],
                          'group': '文本',
                          'internal_names': ['b3.row23.nonfinite_projection']},
 'sampling.noise_bias': {'internal_name': 'b3.row24.sampling_noise_bias',
                         'kind': 'library',
                         'source_rows': [24],
                         'b2_old_names': ['external.row24_exponential_noise'],
                         'group': '文本',
                         'internal_names': ['b3.row24.sampling_noise_bias']},
 'attention.destination_misdirect': {'internal_name': 'b3.row26.attention_destination',
                                     'kind': 'library',
                                     'source_rows': [26],
                                     'b2_old_names': ['26.fia_destination'],
                                     'group': '文本',
                                     'internal_names': ['b3.row26.attention_destination']},
 'attention.denominator_proxy': {'internal_name': 'b3.row28.attention_denominator_proxy',
                                 'kind': 'library',
                                 'source_rows': [28],
                                 'b2_old_names': ['28.fia.query_partition_proxy'],
                                 'group': '文本',
                                 'internal_names': ['b3.row28.attention_denominator_proxy']},
 'norm.variance_over': {'internal_name': 'b3.row30.norm_variance_over',
                        'kind': 'library',
                        'source_rows': [30],
                        'b2_old_names': ['18.variance_over4'],
                        'group': '文本',
                        'internal_names': ['b3.row30.norm_variance_over']},
 'norm.variance_under': {'internal_name': 'b3.row30.norm_variance_under',
                         'kind': 'library',
                         'source_rows': [30],
                         'b2_old_names': ['18.variance_under4'],
                         'group': '文本',
                         'internal_names': ['b3.row30.norm_variance_under']},
 'quant.scale_transfer_corruption': {'internal_name': 'b3.row31.scale_transfer_corruption',
                                     'kind': 'library',
                                     'source_rows': [31],
                                     'b2_old_names': ['31.scale_transfer_break'],
                                     'group': '文本',
                                     'internal_names': ['b3.row31.scale_transfer_corruption']},
 'quant.requant_path': {'internal_name': 'b3.row31.requant_path',
                        'kind': 'library',
                        'source_rows': [31],
                        'b2_old_names': ['31.dequant_requant_path'],
                        'group': '文本',
                        'internal_names': ['b3.row31.requant_path']},
 'vision.input_quant': {'internal_name': 'b3.row32.visual_input_quant',
                        'kind': 'library',
                        'source_rows': [32],
                        'b2_old_names': ['32.conv3d_input_e4m3range_fakequant'],
                        'group': '视觉',
                        'internal_names': ['b3.row32.visual_input_quant']},
 'quant.rounding_bias': {'internal_name': 'b3.row37.rounding_bias',
                         'kind': 'library',
                         'source_rows': [37],
                         'b2_old_names': ['external.row37_rounding_trunc'],
                         'group': '文本',
                         'internal_names': ['b3.row37.rounding_bias']},
 'comm.allreduce_quant.entry': {'internal_name': 'b3.row38.communication_quant.entry',
                                'kind': 'library',
                                'source_rows': [38],
                                'b2_old_names': ['external.row38_entry_int8'],
                                'group': '通信',
                                'internal_names': ['b3.row38.communication_quant.entry']},
 'comm.allreduce_quant.native': {'internal_name': 'b3.row38.communication_quant.native',
                                 'kind': 'library',
                                 'source_rows': [38],
                                 'b2_old_names': ['external.row38_hccl_int8'],
                                 'group': '通信',
                                 'internal_names': ['b3.row38.communication_quant.native']},
 'matmul.accumulation_range': {'internal_name': 'b3.row39.accumulation_range',
                               'kind': 'library',
                               'source_rows': [39],
                               'b2_old_names': ['39.matmul_range'],
                               'group': '文本',
                               'internal_names': ['b3.row39.accumulation_range']},
 'kv.misdirect.in_block': {'internal_name': 'b3.row40.kv_misdirect.in_block',
                           'kind': 'library',
                           'source_rows': [40],
                           'b2_old_names': ['external.row40_in_block'],
                           'group': '文本',
                           'internal_names': ['b3.row40.kv_misdirect.in_block']},
 'kv.misdirect.cross_block': {'internal_name': 'b3.row40.kv_misdirect.cross_block',
                              'kind': 'library',
                              'source_rows': [40],
                              'b2_old_names': ['external.row40_cross_block'],
                              'group': '文本',
                              'internal_names': ['b3.row40.kv_misdirect.cross_block']},
 'kv.tail_corruption': {'internal_name': 'b3.row41.kv_tail_corruption',
                        'kind': 'library',
                        'source_rows': [41],
                        'b2_old_names': ['41.tail_column'],
                        'group': '文本',
                        'internal_names': ['b3.row41.kv_tail_corruption']},
 'weight.bitflip_sign': {'internal_name': 'generic.weight.bitflip_sign',
                         'kind': 'generic',
                         'source_rows': [],
                         'b2_old_names': [],
                         'group': '文本',
                         'internal_names': ['generic.weight.bitflip_sign']},
 'weight.zero': {'internal_name': 'generic.weight.zero',
                 'kind': 'generic',
                 'source_rows': [],
                 'b2_old_names': [],
                 'group': '文本',
                 'internal_names': ['generic.weight.zero']},
 'weight.random': {'internal_name': 'generic.weight.random',
                   'kind': 'generic',
                   'source_rows': [],
                   'b2_old_names': [],
                   'group': '文本',
                   'internal_names': ['generic.weight.random']},
 'weight.precision': {'internal_name': 'generic.weight.precision',
                      'kind': 'generic',
                      'source_rows': [],
                      'b2_old_names': [],
                      'group': '文本',
                      'internal_names': ['generic.weight.precision']},
 'activation.bitflip_sign': {'internal_name': 'generic.activation.bitflip_sign',
                             'kind': 'generic',
                             'source_rows': [],
                             'b2_old_names': [],
                             'group': '文本',
                             'internal_names': ['generic.activation.bitflip_sign']},
 'activation.bitflip_exponent': {'internal_name': 'generic.activation.bitflip_exponent',
                                 'kind': 'generic',
                                 'source_rows': [],
                                 'b2_old_names': [],
                                 'group': '文本',
                                 'internal_names': ['generic.activation.bitflip_exponent']},
 'activation.zero': {'internal_name': 'generic.activation.zero',
                     'kind': 'generic',
                     'source_rows': [],
                     'b2_old_names': [],
                     'group': '文本',
                     'internal_names': ['generic.activation.zero']},
 'activation.nan': {'internal_name': 'generic.activation.nan',
                    'kind': 'generic',
                    'source_rows': [],
                    'b2_old_names': [],
                    'group': '文本',
                    'internal_names': ['generic.activation.nan']},
 'activation.inf': {'internal_name': 'generic.activation.inf',
                    'kind': 'generic',
                    'source_rows': [],
                    'b2_old_names': [],
                    'group': '文本',
                    'internal_names': ['generic.activation.inf']},
 'activation.random': {'internal_name': 'generic.activation.random',
                       'kind': 'generic',
                       'source_rows': [],
                       'b2_old_names': [],
                       'group': '文本',
                       'internal_names': ['generic.activation.random']},
 'activation.precision': {'internal_name': 'generic.activation.precision',
                          'kind': 'generic',
                          'source_rows': [],
                          'b2_old_names': [],
                          'group': '文本',
                          'internal_names': ['generic.activation.precision']},
 'kv.bitflip_sign': {'internal_name': 'generic.kv.bitflip_sign',
                     'kind': 'generic',
                     'source_rows': [],
                     'b2_old_names': [],
                     'group': '文本',
                     'internal_names': ['generic.kv.bitflip_sign']},
 'kv.bitflip_exponent': {'internal_name': 'generic.kv.bitflip_exponent',
                         'kind': 'generic',
                         'source_rows': [],
                         'b2_old_names': [],
                         'group': '文本',
                         'internal_names': ['generic.kv.bitflip_exponent']},
 'kv.zero': {'internal_name': 'generic.kv.zero',
             'kind': 'generic',
             'source_rows': [],
             'b2_old_names': [],
             'group': '文本',
             'internal_names': ['generic.kv.zero']},
 'kv.nan': {'internal_name': 'generic.kv.nan',
            'kind': 'generic',
            'source_rows': [],
            'b2_old_names': [],
            'group': '文本',
            'internal_names': ['generic.kv.nan']},
 'kv.random': {'internal_name': 'generic.kv.random',
               'kind': 'generic',
               'source_rows': [],
               'b2_old_names': [],
               'group': '文本',
               'internal_names': ['generic.kv.random']},
 'kv.precision': {'internal_name': 'generic.kv.precision',
                  'kind': 'generic',
                  'source_rows': [],
                  'b2_old_names': [],
                  'group': '文本',
                  'internal_names': ['generic.kv.precision']},
 'logits.nan': {'internal_name': 'generic.logits.nan',
                'kind': 'generic',
                'source_rows': [],
                'b2_old_names': [],
                'group': '文本',
                'internal_names': ['generic.logits.nan']},
 'logits.inf': {'internal_name': 'generic.logits.inf',
                'kind': 'generic',
                'source_rows': [],
                'b2_old_names': [],
                'group': '文本',
                'internal_names': ['generic.logits.inf']},
 'logits.random': {'internal_name': 'generic.logits.random',
                   'kind': 'generic',
                   'source_rows': [],
                   'b2_old_names': [],
                   'group': '文本',
                   'internal_names': ['generic.logits.random']}}

INTERNAL_TO_PUBLIC = {n:p for p,e in PUBLIC.items() for n in e["internal_names"]}

SAMPLING_COMPAT='sampling.noise_bias'


def sampling_public(model):
    from fault_injection.b3.service_catalogue import SAMPLING_BINDINGS
    return 'sampling.'+SAMPLING_BINDINGS[model].mode


def expert_variant():
    from fault_injection.b3.service_catalogue import BIT_COMMAND, EXPERT_BIT
    return {BIT_COMMAND:dict(internal_name=EXPERT_BIT,internal_names=[EXPERT_BIT],
                             source_rows=[21],kind='library',group='量化',b2_old_names=[])}


def service_public_names(*,model=None,history=False):
    """Public service additions never expand the frozen B.3 registry."""
    from fault_injection.b3.service_catalogue import SERVICE_ONLY
    result = PUBLIC.copy()
    for key, entry in SERVICE_ONLY.items():
        public = entry['public']
        if public in result or key in INTERNAL_TO_PUBLIC:
            raise ValueError('SERVICE_DUPLICATE_PUBLIC_NAME')
        result[public] = dict(internal_name=key, internal_names=[key], source_rows=[entry['row']],
                              kind='library', group=entry.get('group','文本'), b2_old_names=[])
    # The default one-to-one map remains the historical evidence index.
    # A deployment's execution plan names its actual sampler explicitly.
    if model is not None:
        from fault_injection.b3.bindings.config import settings
        cfg = settings()
        if cfg and set(expert_variant()).intersection(cfg.permit):
            result.update(expert_variant())
        public=sampling_public(model)
        if public in result:raise ValueError('SERVICE_DUPLICATE_PUBLIC_NAME')
        result[public]=dict(result[SAMPLING_COMPAT],b2_old_names=[])
        if not history:
            del result[SAMPLING_COMPAT]
    return result


def service_commands():
    """Installed command grammar, including the original exponential alias."""
    from fault_injection.b3.service_catalogue import SAMPLING_BINDINGS,SAMPLING_NAME,SAMPLING_NOISE,variant
    names=service_public_names()
    legacy=names[SAMPLING_COMPAT]
    if legacy['internal_name']!=SAMPLING_NAME:raise ValueError('SERVICE_SAMPLING_NAME')
    for model,op in SAMPLING_BINDINGS.items():
        public=sampling_public(model)
        if public in names:raise ValueError('SERVICE_DUPLICATE_PUBLIC_NAME')
        names[public]=dict(legacy,sampling=variant(SAMPLING_NAME,model),
                           default=op==SAMPLING_NOISE,b2_old_names=[])
        if op==SAMPLING_NOISE:
            names[SAMPLING_COMPAT]=dict(legacy,sampling=names[public]['sampling'],alias_of=public)
    return names


def service_export_names():
    """Exactly one CFE section per explicit command, excluding legacy aliases."""
    from fault_injection.b3.service_catalogue import CONTRACTS,SAMPLING_NAME,SAMPLING_BINDINGS
    catalogue=service_commands()
    names={n for n,e in catalogue.items() if e['internal_name'] in CONTRACTS and 'alias_of' not in e}
    sites=[catalogue[n]['internal_name'] for n in names]
    if (set(sites)!=CONTRACTS.keys() or sites.count(SAMPLING_NAME)!=len(SAMPLING_BINDINGS)
            or len(sites)!=len(CONTRACTS)+len(SAMPLING_BINDINGS)-1):
        raise ValueError('SERVICE_NAME_MAPPING')
    return names


def precision_commands(config):
    """Recognized request syntax. This set never selects a reader or grants a trial."""
    names = service_export_names() | {SAMPLING_COMPAT}
    if config is not None:
        names.update(expert_variant().keys() & set(config.permit))
    return names


def sampling_choice(recipes):
    """Identify a single, jointly reported sampler. Never infer it from the alias."""
    from fault_injection.b3.service_catalogue import SAMPLING_BINDINGS,SAMPLING_NAME,variant
    for model in SAMPLING_BINDINGS:
        spec=variant(SAMPLING_NAME,model)
        if recipes and all(r.get('name')==SAMPLING_NAME and
                           all(r.get(k)==v for k,v in spec.items()) for r in recipes):
            return sampling_public(model)
    return None


# The ordinary service catalogue and the frozen B.3 names are unchanged.
# This selector only resolves command syntax. The signed-off scope, permit,
# actual topology and held recovery policy are checked by the service.
RESIDENT_CODES='q4-ep-resident-codes'
RESIDENT_SCALES='q4-ep-resident-scales'
PACKED_COMMAND='weight.expert_i4_code_offset'
SCALE_COMMAND='weight.scale_corruption'


def resident_entry(task):
    if task==RESIDENT_CODES:
        from fault_injection.b3.service_quant_roles import W4_CODE
        if PACKED_COMMAND in service_public_names() or W4_CODE in INTERNAL_TO_PUBLIC:
            raise ValueError('SERVICE_DUPLICATE_RESIDENT_NAME')
        return PACKED_COMMAND,dict(internal_name=W4_CODE,internal_names=[W4_CODE],source_rows=[2],
                                   kind='library',group='文本',b2_old_names=[],dedicated_only=True)
    if task==RESIDENT_SCALES:
        return SCALE_COMMAND,PUBLIC[SCALE_COMMAND].copy()
    raise ValueError('UNKNOWN_RESIDENT_SCOPE')


def command_catalogue(names):
    if PACKED_COMMAND in names:
        if set(names)!={PACKED_COMMAND}:
            raise ValueError('SERVICE_MIXED_RESIDENT_SCOPE')
        return dict([resident_entry(RESIDENT_CODES)])
    catalogue=service_public_names() if set(names)==set(PUBLIC) else service_commands()
    if set(names).intersection(expert_variant()):
        catalogue.update(expert_variant())
    return {k:v for k,v in catalogue.items() if k in names}


def internal_name(name, catalogue=PUBLIC):
    if name not in catalogue:raise ValueError("B3_UNKNOWN_PUBLIC_NAME")
    return catalogue[name]["internal_name"]

def row_filter(value, catalogue=PUBLIC):
    if not re.fullmatch(r"row[1-9][0-9]*",value):raise ValueError("B3_ROW_FILTER_INVALID")
    row=int(value[3:])
    if not any(row in e["source_rows"] for e in catalogue.values()):raise ValueError("B3_ROW_FILTER_UNKNOWN")
    return row
