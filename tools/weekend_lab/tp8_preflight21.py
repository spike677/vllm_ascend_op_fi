"""No-device probe of the installed service. No model loading or NPU calls."""
import hashlib
import json
from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys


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


def main():
    check(not list(Path('/dev').glob('davinci*')), 'DEVICE')
    profile = os.environ['DCAT_SERVICE_PROFILE']
    v41 = profile == 'v41-tp8-ep8'
    check(v41 or profile == 'q4-tp8', 'PROFILE')
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
    from vllm.plugins import load_general_plugins
    from vllm.v1.engine.core import EngineCoreProc
    from dcatpfi_tools import service_native as native
    from fault_injection.b3 import service_worker as worker, service_profiles as profiles
    from acl.rt import memcpy
    import torch
    import torch_npu

    load_general_plugins()
    check(native.plugin_ready() and hasattr(EngineCoreProc, 'dcat_service_boundary'), 'PLUGIN')
    common = ['serve', '/model', '--tensor-parallel-size', '8', '--enforce-eager',
              '--quantization','ascend','--worker-extension-cls',native.WORKER,
              '--middleware', native.MIDDLEWARE]
    if v41:
        extra = ['--served-model-name','dsv41-w4a8-1017','--port','8020',
                 '--data-parallel-size','1','--data-parallel-size-local','1','--enable-expert-parallel',
                 '--no-enable-prefix-caching','--no-async-scheduling','--max-model-len','32768',
                 '--max-num-seqs','16','--max-num-batched-tokens','16384','--gpu-memory-utilization','0.9',
                 '--block-size','128','--tokenizer-mode','deepseek_v41','--reasoning-parser','deepseek_v41',
                 '--tool-call-parser','deepseek_v41','--enable-auto-tool-choice','--safetensors-load-strategy','lazy',
                 '--engram-config','{"cpu_offload":true,"dp_shared_memory":false}',
                 '--additional-config','{"enable_cpu_binding":true,"enable_shared_expert_dp":true}']
    else:
        extra = ['--served-model-name','acceptance','--port','19729','--dtype','bfloat16',
                 '--distributed-executor-backend','mp','--enable-prefix-caching','--async-scheduling',
                 '--enable-prompt-tokens-details','--max-model-len','8192','--max-num-seqs','8',
                 '--max-num-batched-tokens','8192','--seed','42','--language-model-only',
                 '--limit-mm-per-prompt','{"image":0,"video":0}','--gpu-memory-utilization','0.8',
                 '--trust-remote-code']
    argv = common + ['--host','127.0.0.1'] + extra
    parser=FlexibleArgumentParser()
    cli=ServeSubcommand()
    cli.subparser_init(parser.add_subparsers())
    args=parser.parse_args(argv)
    cli.validate(args)
    args.model=args.model_tag
    native.validate(args)
    actual=AsyncEngineArgs.from_cli_args(args)
    check(actual.enforce_eager and actual.tensor_parallel_size==8 and
          actual.enable_expert_parallel == v41 and actual.max_num_seqs==(16 if v41 else 8) and
          actual.async_scheduling==actual.enable_prefix_caching== (not v41),'ARGUMENTS')
    for field, bad in [('tensor_parallel_size',2), ('enforce_eager', False),
                       ('worker_extension_cls','unrelated.Extension')]:
        old = getattr(args, field)
        setattr(args, field, bad)
        try:
            native.validate(args)
        except RuntimeError:
            pass
        else:
            raise ValueError('UNEXPECTED_ACCEPTANCE:'+field)
        finally:
            setattr(args, field, old)
    deployment = profiles.PROFILES[profile]
    check(deployment.tp==8 and deployment.ep==v41,'PROFILE_POLICY')
    extra_proof={}
    # Select the manifest by installed capabilities. Missing contracts must
    # also be detected when a damaged wheel reports only the legacy nine.
    installed={p.as_posix() for p in metadata.files('demoncatpfi')}
    has_text='fault_injection/b3/service_text.py' in installed
    visual_artifact=metadata.version('demoncatpfi') in ('0.5.0.dev2026121712','0.5.0.dev2026121713')
    if visual_artifact:
        from fault_injection.b3 import service_visual_site
        from dcatpfi_tools import service_encoder
        check('b3.row20.image_previous' in worker.RECIPES and
              all('fault_injection/b3/service_visual'+s+'.py' in installed
                  for s in ('','_site','_read','_rows','_ops','_cache')) and
              'dcatpfi_tools/service_encoder.py' in installed and
              callable(service_visual_site.candidate) and callable(service_encoder.encoder_fence),
              'MISSING_VISUAL')
    if visual_artifact or metadata.version('demoncatpfi')=='0.5.0.dev2026121710':
        from fault_injection.b3 import service_attention_survey, service_attention_snapshot
        check(all('fault_injection/b3/service_attention_'+name+'.py' in installed
                  for name in ('snapshot','survey')) and
              callable(service_attention_survey.AttentionSurvey) and
              callable(service_attention_snapshot.mla_record), 'ATTENTION_IMPORT')
    if visual_artifact or metadata.version('demoncatpfi') in ('0.5.0.dev2026121709','0.5.0.dev2026121710'):
        check('b3.row28.attention_denominator_proxy' in worker.RECIPES and
              all('fault_injection/b3/service_replay'+k+'.py' in installed
                  for k in ('','_ops','_pages','_site','_step')), 'MISSING_MASS')
        from fault_injection.b3 import service_replay, service_replay_site
        check(all(callable(f) for f in (service_replay.Q4Replay, service_replay.V41Replay,
              service_replay_site.candidate)), 'MASS_IMPORT')
    if visual_artifact or metadata.version('demoncatpfi') in ('0.5.0.dev2026121708','0.5.0.dev2026121709','0.5.0.dev2026121710'):
        check('b3.row26.attention_destination' in worker.RECIPES and
              all('fault_injection/b3/service_destination'+k+'.py' in installed
                  for k in ('','_group','_ops','_read','_site')), 'MISSING_DESTINATION')
        from fault_injection.b3 import service_destination, service_destination_site
        check(all(callable(f) for f in (service_destination.Q4Destination, service_destination.V41Destination,
              service_destination_site.candidate)), 'DESTINATION_IMPORT')
    if visual_artifact or metadata.version('demoncatpfi') in ('0.5.0.dev2026121707','0.5.0.dev2026121708','0.5.0.dev2026121709','0.5.0.dev2026121710'):
        check(all('fault_injection/b3/service_matmul_'+k+'.py' in installed
                  for k in ('v41','site','reduce')), 'MISSING_RANGE_V41')
        from fault_injection.b3 import service_matmul_site, service_matmul_reduce, service_matmul_v41
        check(callable(service_matmul_site.candidate) and callable(service_matmul_reduce.HCRead)
              and callable(service_matmul_v41.V41Range),'RANGE_V41_IMPORT')
    if visual_artifact or metadata.version('demoncatpfi') in ('0.5.0.dev2026121706','0.5.0.dev2026121707','0.5.0.dev2026121708','0.5.0.dev2026121709','0.5.0.dev2026121710'):
        check('b3.row39.accumulation_range' in worker.RECIPES and
              all('fault_injection/b3/service_matmul_'+k+'.py' in installed
                  for k in ('head','call','layout','ops','result','private')), 'MISSING_RANGE_MODULE')
    reduction=metadata.version('demoncatpfi')=='0.5.0.dev2026121617'
    if reduction:
        check('b3.row19.accumulation_precision' in worker.RECIPES and
              all('fault_injection/b3/service_reduction'+k+'.py' in installed
                  for k in ('','_site','_ops','_read')), 'MISSING_ORDER_MODULE')
    vocab=reduction or metadata.version('demoncatpfi') in ('0.5.0.dev2026121615','0.5.0.dev2026121616')
    if vocab:
        check('b3.row12.vocabulary_collapse' in worker.RECIPES and
              all('fault_injection/b3/service_vocabulary'+k+'.py' in installed
                  for k in ('','_site','_ops','_read','_group')), 'MISSING_VOCAB_MODULE')
    gated=vocab or metadata.version('demoncatpfi')=='0.5.0.dev2026121614'
    if gated:
        check('b3.row3.activation_precision' in worker.RECIPES and
              all('fault_injection/b3/service_'+k+'.py' in installed
                  for k in ('gate','gate_ops','gate_call')), 'MISSING_GATE_MODULE')
    if gated or metadata.version('demoncatpfi') in ('0.5.0.dev2026121612','0.5.0.dev2026121613'):
        check('b3.row41.kv_tail_corruption' in worker.RECIPES and
              'fault_injection/b3/service_tail.py' in installed and len(worker.RECIPES)==(24 if reduction else 23 if vocab else 22 if gated else 21),
              'MISSING_TAIL_MODULE')
    if gated or metadata.version('demoncatpfi') in ('0.5.0.dev2026121608','0.5.0.dev2026121609','0.5.0.dev2026121610','0.5.0.dev2026121611','0.5.0.dev2026121612','0.5.0.dev2026121613'):
        check({'b3.row7.expert_overflow','b3.row13.router_round'}<=worker.RECIPES.keys()
              and all('fault_injection/b3/service_'+k+'.py' in installed
                      for k in ('moe','moe_sources','moe_call','dispatch_ops')),
              'MISSING_MOE_MODULE')
    if gated or metadata.version('demoncatpfi') in ('0.5.0.dev2026121605','0.5.0.dev2026121606','0.5.0.dev2026121607','0.5.0.dev2026121608','0.5.0.dev2026121609','0.5.0.dev2026121610','0.5.0.dev2026121611','0.5.0.dev2026121612','0.5.0.dev2026121613'):
        check('b3.row7.mlp_contribution_loss' in worker.RECIPES and
              all('fault_injection/b3/service_'+k+'.py' in installed for k in ('mlp','expert_ops')),
              'MISSING_MLP_MODULE')
    if gated or metadata.version('demoncatpfi') in ('0.5.0.dev2026121603','0.5.0.dev2026121604','0.5.0.dev2026121605','0.5.0.dev2026121606','0.5.0.dev2026121607','0.5.0.dev2026121608','0.5.0.dev2026121609','0.5.0.dev2026121610','0.5.0.dev2026121611','0.5.0.dev2026121612','0.5.0.dev2026121613'):
        from fault_injection.b3.service_key_reference import key_reference
        check(callable(key_reference) and 'fault_injection/b3/service_key_reference.py' in installed,
              'MISSING_KEY_REFERENCE')
    if gated or metadata.version('demoncatpfi') in ('0.5.0.dev2026121602','0.5.0.dev2026121603','0.5.0.dev2026121604','0.5.0.dev2026121605','0.5.0.dev2026121606','0.5.0.dev2026121607','0.5.0.dev2026121608','0.5.0.dev2026121609','0.5.0.dev2026121610','0.5.0.dev2026121611','0.5.0.dev2026121612','0.5.0.dev2026121613'):
        check(all('fault_injection/b3/service_'+k+'.py' in installed for k in
                  ('v41_alias','v41_cache','swa_write')),'MISSING_JOINT_MODULE')
        from fault_injection.b3.service_v41_cache import joint_candidate
        from fault_injection.b3.service_v41_alias import alias_candidate
        check(callable(joint_candidate) and callable(alias_candidate),'JOINT_IMPORT')
    if gated or metadata.version('demoncatpfi') in ('0.5.0.dev2026121601','0.5.0.dev2026121602','0.5.0.dev2026121603','0.5.0.dev2026121604','0.5.0.dev2026121605','0.5.0.dev2026121606','0.5.0.dev2026121607','0.5.0.dev2026121608','0.5.0.dev2026121609','0.5.0.dev2026121610','0.5.0.dev2026121611','0.5.0.dev2026121612','0.5.0.dev2026121613'):
        check(has_text and 'b3.row14.key_integer_quant.token_post' in worker.RECIPES and
              all('fault_injection/b3/service_qsa_'+k+'.py' in installed for k in ('cache','pages','state')),
              'MISSING_QSA_MAIN_MODULE')
    if gated or metadata.version('demoncatpfi') in ('0.5.0.dev2026121510','0.5.0.dev2026121511','0.5.0.dev2026121601','0.5.0.dev2026121602','0.5.0.dev2026121603','0.5.0.dev2026121604','0.5.0.dev2026121605','0.5.0.dev2026121606','0.5.0.dev2026121607','0.5.0.dev2026121608','0.5.0.dev2026121609','0.5.0.dev2026121610','0.5.0.dev2026121611','0.5.0.dev2026121612','0.5.0.dev2026121613'):
        check(has_text and 'b3.row15.alias_write_loss' in worker.RECIPES and
              all('fault_injection/b3/service_'+k+'.py' in installed for k in ('alias','gdn')),
              'MISSING_ALIAS_MODULE')
    if metadata.version('demoncatpfi') in ('0.5.0.dev2026121508','0.5.0.dev2026121509'):
        check(has_text,'MISSING_ROLE_MODULE')
    if has_text or 'b3.row22.position_row_swap' in worker.RECIPES:
        extra_proof=role_sources(v41,worker)
    if hasattr(deployment, 'trial'):
        check(not deployment.trial, 'UNEXPECTED_TRIAL')
        sites=worker.resolve_sites(None,deployment,tuple(worker.RECIPES))
        check(len(sites)==9 and all('SERVICE_GROUP_DEVICE_UNVERIFIED' in s.get('reason','')
                                    for s in sites.values()),'UNEXPECTED_TRIAL')
    else:
        from fault_injection.b3.service_admission import permit
        check((extra_proof or len(worker.RECIPES)==9) and not os.environ.get('DCAT_SERVICE_TRIAL_FILE'),'NO_OPERATOR')
        sites={}
        for name in worker.RECIPES:
            try:
                permit(name, None, 0, (), {})
            except ValueError as exc:
                check(str(exc)=='SERVICE_READ_ONLY','READ_ONLY')
                sites[name]=dict(reason=str(exc),binding='model not loaded')
            else:
                raise ValueError('UNEXPECTED_TRIAL')
    import configparser
    subprocess.run(['dcat','--help'], check=True, capture_output=True)
    subprocess.run(['dcatpfi-registry','export-cfe','--output','/tmp/candidate.cfe'], check=True)
    c=configparser.ConfigParser(interpolation=None, strict=True)
    c.read('/tmp/candidate.cfe')
    check(len(c.sections())==len(sites) and all(set(c[k])=={'+','-','?','mechanism'} for k in c.sections()),'CFE')
    if extra_proof:
        from dcatpfi_tools.records import section
        for name in extra_proof['public']:
            s=c[section(name)]
            check(s['mechanism']==name and all(s[op].split()==['dcatpfi-registry',verb,'#mechanism#']
                  for op,verb in (('+','enable'),('?','status'),('-','disable'))),'CFE_TARGET:'+name)
        schemas={}
        for name in (('inplace_partial_rotary_mul','npu_sparse_flash_mla') if v41 else ('npu_rms_norm','npu_rotary_mul')):
            op=getattr(torch.ops._C_ascend if v41 else torch.ops.npu,name,None)
            schemas[name]=str(op.default._schema) if op is not None and hasattr(op,'default') else None
        extra_proof['schema_before_worker_init']=schemas
    operators={}
    for name in ('npu_dynamic_quant','npu_quant_matmul'):
        check(callable(getattr(torch_npu,name)), name)
        operators[name]=str(getattr(torch.ops.npu,name).default._schema)
    check(all(a in operators['npu_quant_matmul'] for a in ('x1','x2','scale','pertoken_scale')),'QMM')
    check(callable(memcpy) and not os.environ.get('DCAT_SERVICE_MEASURE'),'ACL')
    src={m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (worker,profiles,native)}
    parsed=parsed_config(v41)
    if v41 and os.environ.get('DCAT_CHECK_FULL_SHA256'):
        import importlib.util
        path=Path('/opt/v41_roles45.py')
        proof_sha=hashlib.sha256(path.read_bytes()).hexdigest()
        check(proof_sha==os.environ['DCAT_CHECK_FULL_SHA256'],'FULL_PROBE_HASH')
        spec=importlib.util.spec_from_file_location('check_v41_reference',path)
        reference=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        proof=reference.installed(Path('/model'))
        check(proof['reference_match'] and parsed['source']==proof['metadata']['config.json'],'FULL_ID')
        parsed['full']=dict(proof,probe_sha256=proof_sha)
    print('PROOF21 '+json.dumps(dict(plugin=True,parsed=parsed,profile=profile,argv=argv,sites=sites,software=src,
          versions={k:metadata.version(k) for k in ('vllm','vllm-ascend','torch','torch-npu')},
          cfe=len(c.sections()),operators=operators,roles=extra_proof,negative_arguments=3,
          devices_used=False,qualified=False,loaded_model=False,trial=False,
          actual_field_parameters_verified=False,scope='reference arguments only',measurement=False)))


if __name__=='__main__':
    main()
