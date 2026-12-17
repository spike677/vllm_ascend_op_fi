"""Plugin-free inspection of one TP8 reference configuration in a device-less image.

No inference service, service-side control, registration or trial is started.
This tool deliberately does not call any controller startup or patch routine.
"""
import configparser
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tp8_preflight21 import parsed_config, role_sources


def require(value, name):
    if not value:
        raise ValueError('STATIC_' + name)


def prepare(env, eps):
    require(not any(k.startswith('DCAT_') and v for k,v in env.items()),'CONTROL_ENV')
    allowed = set(filter(None,env.get('VLLM_PLUGINS','').split(',')))
    if not allowed:
        allowed = {e.name for e in eps if e.group.startswith('vllm.')
                   and e.module.split('.',1)[0] in ('vllm_ascend','vllm')}
    excluded = {e.name for e in eps if e.group.startswith('vllm.') and
                e.value.startswith(('dcatpfi_tools.', 'fault_injection.'))}
    allowed -= excluded | {'dcatpfi_service'}
    # An empty string permits entry point auto-discovery in some versions.
    env['VLLM_PLUGINS'] = ','.join(sorted(allowed)) or '__no_vllm_plugins__'
    return sorted(allowed)


def verify_idle():
    from vllm.v1.engine.core import EngineCoreProc
    from dcatpfi_tools import service_native
    require(not hasattr(EngineCoreProc,'dcat_service_boundary') and
            getattr(service_native,'_registered',None) is None and
            'dcatpfi_service' not in os.environ['VLLM_PLUGINS'].split(',') and
            not os.environ.get('DCAT_SERVICE_ENABLED'), 'UNEXPECTED_REGISTRATION')


def read_only_args(v41):
    from dcatpfi_tools import service_discovery as discover
    args = ['serve','/model','--tensor-parallel-size','8','--enforce-eager',
            '--quantization','ascend','--worker-extension-cls',discover.WORKER,
            '--middleware',discover.MIDDLEWARE]
    if v41:
        return args + ['--host','127.0.0.1','--served-model-name','dsv41-w4a8-1017','--port','8020',
            '--data-parallel-size','1','--data-parallel-size-local','1','--enable-expert-parallel',
            '--no-enable-prefix-caching','--no-async-scheduling','--max-model-len','32768',
            '--max-num-seqs','16','--max-num-batched-tokens','16384','--gpu-memory-utilization','0.9',
            '--block-size','128','--tokenizer-mode','deepseek_v41','--reasoning-parser','deepseek_v41',
            '--tool-call-parser','deepseek_v41','--enable-auto-tool-choice','--safetensors-load-strategy','lazy',
            '--engram-config','{"cpu_offload":true,"dp_shared_memory":false}',
            '--additional-config','{"enable_cpu_binding":true,"enable_shared_expert_dp":true}']
    return args + ['--dtype','bfloat16','--enable-prefix-caching',
            '--async-scheduling','--max-num-seqs','8','--max-model-len','8192',
            '--max-num-batched-tokens','8192','--limit-mm-per-prompt','{"image":1,"video":0}']


def main():
    require(sys.argv[1:] in ([], ['q4'], ['v41']), 'MODEL')
    v41 = sys.argv[1:] == ['v41']
    require(not list(Path('/dev').glob('davinci*')) and 'vllm' not in sys.modules,'ISOLATED')
    eps = [e for d in metadata.distributions() for e in d.entry_points]
    allowed = prepare(os.environ,eps)
    print('Framework plugins',allowed,flush=True)
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
    from fault_injection.b3 import service_worker as worker, service_visual_site, service_admission
    from dcatpfi_tools import service_encoder
    from dcatpfi_tools.records import section
    import torch
    import torch_npu
    verify_idle()
    require(callable(service_encoder.encoder_fence) and callable(service_visual_site.candidate),
            'IMPORTS')
    from dcatpfi_tools import service_discovery
    args = read_only_args(v41)
    cli = ServeSubcommand()
    parser = FlexibleArgumentParser()
    cli.subparser_init(parser.add_subparsers())
    parsed = parser.parse_args(args)
    cli.validate(parsed)
    parsed.model = parsed.model_tag
    config = AsyncEngineArgs.from_cli_args(parsed)
    service_discovery.validate(parsed)
    require(config.enforce_eager and config.tensor_parallel_size==8 and
            config.enable_expert_parallel is v41 and config.data_parallel_size==1 and
            config.enable_prefix_caching is (not v41) and config.async_scheduling is (not v41)
            and config.max_num_seqs==(16 if v41 else 8) and not config.language_model_only, 'PARSER')
    result = parsed_config(v41)
    if v41:
        import v41_roles45
        proof = v41_roles45.installed(Path('/model'))
        require(proof['reference_match'] and not proof['bound'] and not proof['actual_routing_proven']
                and proof['metadata']['config.json']==result['source'], 'FULL_MODEL')
        result['full'] = dict(proof, probe_sha256=hashlib.sha256(Path(v41_roles45.__file__).read_bytes()).hexdigest())
    roles = role_sources(v41,worker)
    require(roles['files'] and not roles['bound'],'ROLE')
    for name in worker.RECIPES:
        try:
            service_admission.permit(name,None,0,(),{})
        except ValueError as exc:
            require(str(exc)=='SERVICE_READ_ONLY','NO_GRANT')
        else:
            raise ValueError('STATIC_UNEXPECTED_AUTHORITY')
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'candidate.cfe'
        subprocess.run(['dcatpfi-registry','export-cfe','--output',str(path)],check=True)
        c = configparser.ConfigParser(interpolation=None, strict=True)
        c.read(path)
        require(len(c.sections())==len(roles['public'])==len(worker.RECIPES),'COUNT')
        for name in roles['public']:
            s=c[section(name)]
            require(s['mechanism']==name and all(s[op].split()==['dcatpfi-registry',verb,'#mechanism#']
                    for op,verb in (('+','enable'),('?','status'),('-','disable'))),'CFE')
    operators = {k:str(getattr(torch.ops.npu,k).default._schema)
                 for k in ('npu_dynamic_quant','npu_quant_matmul')}
    require(all(hasattr(torch_npu,k) for k in operators) and
            all(k in operators['npu_quant_matmul'] for k in ('x1','x2','scale','pertoken_scale')),
            'OPERATORS')
    verify_idle()
    doc = dict(software={m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                         for m in (worker,service_visual_site,service_encoder,service_discovery)},
               framework_plugins=allowed,plugin=False,control_started=False,
               versions={k:metadata.version(k) for k in ('vllm','vllm-ascend','torch','torch-npu')},
               roles=roles,argv=args,parsed=result,cfe=len(c.sections()),operators=operators,
               devices_used=False,loaded_model=False,trial=False,qualified=False,
               actual_field_parameters_verified=False, actual_routing_proven=False,
               scope=('V4.1 TP8 EP8' if v41 else 'Qwen4 TP8')+' reference parser and installed static entries only')
    print('STATIC41 '+json.dumps(doc,sort_keys=True))


if __name__=='__main__':
    main()
