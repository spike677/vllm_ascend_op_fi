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
    if hasattr(deployment, 'trial'):
        check(not deployment.trial, 'UNEXPECTED_TRIAL')
        sites=worker.resolve_sites(None,deployment,tuple(worker.RECIPES))
        check(len(sites)==9 and all('SERVICE_GROUP_DEVICE_UNVERIFIED' in s.get('reason','')
                                    for s in sites.values()),'UNEXPECTED_TRIAL')
    else:
        from fault_injection.b3.service_admission import permit
        check(len(worker.RECIPES)==9 and not os.environ.get('DCAT_SERVICE_TRIAL_FILE'),'NO_OPERATOR')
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
    operators={}
    for name in ('npu_dynamic_quant','npu_quant_matmul'):
        check(callable(getattr(torch_npu,name)), name)
        operators[name]=str(getattr(torch.ops.npu,name).default._schema)
    check(all(a in operators['npu_quant_matmul'] for a in ('x1','x2','scale','pertoken_scale')),'QMM')
    check(callable(memcpy) and not os.environ.get('DCAT_SERVICE_MEASURE'),'ACL')
    src={m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (worker,profiles,native)}
    print('PROOF21 '+json.dumps(dict(plugin=True,parsed=parsed_config(v41),profile=profile,argv=argv,sites=sites,software=src,
          versions={k:metadata.version(k) for k in ('vllm','vllm-ascend','torch','torch-npu')},
          cfe=len(c.sections()),operators=operators,negative_arguments=3,
          devices_used=False,qualified=False,loaded_model=False,trial=False,
          actual_field_parameters_verified=False,scope='reference arguments only',measurement=False)))


if __name__=='__main__':
    main()
