"""CPU-only parser and reader checks, without historical launch dispatch."""
import hashlib
from pathlib import Path


def parsed_config(v41):
    # Read the actual config through the plugin-registered parser, without a model or device.
    from types import SimpleNamespace
    from vllm.transformers_utils.config import get_config, get_hf_text_config
    from fault_injection.b3.service_admission import identify, Q4, V41
    source=Path('/model/config.json')
    cfg=get_config('/model',trust_remote_code=False)
    text=get_hf_text_config(cfg)
    model=SimpleNamespace(hf_config=cfg,hf_text_config=text)
    role=identify(SimpleNamespace(vllm_config=SimpleNamespace(model_config=model)))
    check(role is (V41 if v41 else Q4),'PARSED_MODEL_IDENTITY')
    return dict(source=hashlib.sha256(source.read_bytes()).hexdigest(),role=role.role,
                outer=cfg.model_type,text=text.model_type,architectures=list(cfg.architectures),
                parser=type(cfg).__name__,text_parser=type(text).__name__)


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def role_sources(v41,worker):
    """Check the installed role files against the selected image, without model construction."""
    import importlib.util
    from dcatpfi_tools.b3_public_names import PUBLIC
    from fault_injection.b3 import service_text as text
    from fault_injection.b3 import service_v41_rotary as rotary, service_v41_text as norm
    expected={
        'norm.output_gain':'b3.row18.norm_output','norm.variance_over':'b3.row30.norm_variance_over',
        'norm.variance_under':'b3.row30.norm_variance_under','rope.position_clip':'b3.row6.position_clip',
        'rope.position_row_swap':'b3.row22.position_row_swap',
        'projection.input_buffer_swap':'b3.row20.input_buffer_swap',
        'quant.activation_requant':'b3.row11.activation_requant',
        'quant.batch_scale_crowding':'b3.row10.batch_scale_crowding',
        'quant.rounding_bias':'b3.row37.rounding_bias','quant.saturation':'b3.row9.quant_saturation',
        'quant.scale_overestimate':'b3.row10.scale_overestimate',
        'quant.scale_transfer_corruption':'b3.row31.scale_transfer_corruption',
        'weight.requant_bias':'b3.row2.weight_requant','weight.scale_corruption':'b3.row21.weight_scale_corruption'}
    alias='b3.row15.alias_write_loss' in worker.RECIPES
    if alias:
        from fault_injection.b3 import service_gdn as gdn
        expected['attention.alias_write_loss']='b3.row15.alias_write_loss'
    main='b3.row14.key_integer_quant.token_post' in worker.RECIPES
    if main:
        from fault_injection.b3 import service_qsa_cache as cache
        expected.update({'kv.key_quant.int4.token_post':'b3.row14.key_integer_quant.token_post',
                         'kv.misdirect.in_block':'b3.row40.kv_misdirect.in_block'})
    mlp = 'b3.row7.mlp_contribution_loss' in worker.RECIPES
    if mlp:
        expected['mlp.contribution_loss']='b3.row7.mlp_contribution_loss'
        from fault_injection.b3 import service_mlp
    if 'b3.row41.kv_tail_corruption' in worker.RECIPES:
        from fault_injection.b3.service_tail import TailLease
        check(callable(TailLease.call),'TAIL_IMPORT')
        expected['kv.tail_corruption']='b3.row41.kv_tail_corruption'
    moe='b3.row13.router_round' in worker.RECIPES
    if moe:
        from fault_injection.b3 import service_moe, service_moe_call
        from dcatpfi_tools.b3_public_names import service_public_names
        PUBLIC=service_public_names()
        expected.update({'moe.expert_overflow':'b3.row7.expert_overflow',
                         'moe.router_round':'b3.row13.router_round'})
    if 'b3.row28.attention_denominator_proxy' in worker.RECIPES:
        expected['attention.denominator_proxy']='b3.row28.attention_denominator_proxy'
    if 'b3.row26.attention_destination' in worker.RECIPES:
        expected['attention.destination_misdirect']='b3.row26.attention_destination'
    if 'b3.row39.accumulation_range' in worker.RECIPES:
        from fault_injection.b3 import service_matmul_head, service_matmul_call, service_matmul_result
        check(callable(service_matmul_head.Q4Range) and callable(service_matmul_call.OperandCall)
              and callable(service_matmul_result.verify_pair), 'RANGE_IMPORT')
        expected['matmul.accumulation_range']='b3.row39.accumulation_range'
    if 'b3.row24.sampling_noise_bias' in worker.RECIPES:
        from fault_injection.b3 import service_sampling, service_sampling_site
        check(callable(service_sampling.Q4Sampling) and callable(service_sampling.V41Sampling)
              and callable(service_sampling_site.inspect_reader),'SAMPLING_IMPORT')
        expected['sampling.noise_bias']='b3.row24.sampling_noise_bias'
    if 'b3.row23.nonfinite_projection' in worker.RECIPES:
        from fault_injection.b3 import service_nonfinite_head, service_nonfinite_shared, service_nonfinite_group
        from fault_injection.b3.service_nonfinite_call import SharedRead
        check(callable(service_nonfinite_head.Q4Nonfinite) and callable(service_nonfinite_shared.candidate)
              and callable(service_nonfinite_group.validate_group) and callable(SharedRead), 'OUTPUT_IMPORT')
        expected['projection.nonfinite']='b3.row23.nonfinite_projection'
    if 'b3.row19.accumulation_precision' in worker.RECIPES:
        from fault_injection.b3 import service_reduction_site, service_reduction
        check(callable(service_reduction_site.candidate) and callable(service_reduction.OrderBinding),
              'ORDER_IMPORT')
        expected['lm_head.accumulation_precision']='b3.row19.accumulation_precision'
    vocab='b3.row12.vocabulary_collapse' in worker.RECIPES
    if vocab:
        from fault_injection.b3 import service_vocabulary_site as heads
        expected['lm_head.vocabulary_collapse']='b3.row12.vocabulary_collapse'
    gate='b3.row3.activation_precision' in worker.RECIPES
    if gate:
        from fault_injection.b3 import service_gate
        expected['activation.swiglu_precision']='b3.row3.activation_precision'
    visual = 'b3.row20.image_previous' in worker.RECIPES
    if visual:
        from fault_injection.b3 import service_visual_site
        expected.update({'vision.compute_precision':'b3.row16.visual_compute_precision',
                         'vision.spatial_padding':'b3.row17.spatial_padding',
                         'vision.input_quant':'b3.row32.visual_input_quant',
                         'vision.operand_quant':'b3.row20.visual_operand_quant',
                         'vision.image_previous':'b3.row20.image_previous'})
    check(set(worker.RECIPES)==set(expected.values()) and
          all(PUBLIC[k]['internal_name']==v for k,v in expected.items()),'ROLE_ROUTES')
    modules={**norm.SOURCES,**rotary.DEPS} if v41 else {**text.COMMON,**text.NORM_DEPS,text.QSA:text.PATHS}
    files={}
    if visual:
        modules.update(service_visual_site.SOURCES['v41' if v41 else 'q4'])
    if vocab:
        modules.update({k:h[int(v41)] for k,h in heads.SOURCES.items()})
    if moe:
        modules.update(service_moe.SOURCES['v41' if v41 else 'q4'])
    if 'b3.row24.sampling_noise_bias' in worker.RECIPES:
        modules.update(service_sampling_site.SOURCES['v41' if v41 else 'q4'])
    if v41 and 'b3.row23.nonfinite_projection' in worker.RECIPES:
        modules[service_nonfinite_shared.REPLAY]=service_nonfinite_shared.REPLAY_SHA
    if gate:
        modules[service_gate.SHARED]=service_gate.SHARED_HASH['v41' if v41 else 'q4']
        if not v41:
            modules[service_gate.ACTIVATION]=service_gate.ACTIVATION_HASH
    if mlp and not v41:
        modules.update(service_mlp.Q4_SOURCES)
    if main and not v41:
        modules.update(cache.SOURCES)
    if alias and not v41:
        modules.update(gdn.SOURCES)
        root,=map(Path,importlib.util.find_spec('fla_npu').submodule_search_locations)
        path=root/'libfla_npu_stable.so'
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        check(digest==gdn.LAUNCHER,'GDN_NATIVE_SHA')
        files[path.name]=dict(sha256=digest,matched=True)
    for module,accept in modules.items():
        pkg,*parts=module.split('.')
        roots=importlib.util.find_spec(pkg).submodule_search_locations
        paths={Path(p).joinpath(*parts).with_suffix('.py').resolve() for p in roots}
        paths.update(Path(p).joinpath(*parts,'__init__.py').resolve() for p in roots)
        matches=sorted({p for p in paths if p.is_file()})
        actual=hashlib.sha256(matches[0].read_bytes()).hexdigest() if len(matches)==1 else None
        files[module]=dict(sha256=actual,matched=actual in accept if isinstance(accept,dict) else actual==accept)
    return dict(files=files,public=expected,scope='static source only',bound=False)
