"""Plugin-free inspection of one reference configuration in a device-less image.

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


def read_only_args(v41, dp2=False, *, development=False):
    require(type(development) is bool and (not development or (dp2 and not v41)), 'DEVELOPMENT_SCOPE')
    from dcatpfi_tools import service_discovery as discover
    args = ['serve','/model','--tensor-parallel-size','1' if development else '2' if dp2 and not v41 else '8','--enforce-eager',
            '--quantization','ascend','--worker-extension-cls',discover.WORKER,
            '--middleware',discover.MIDDLEWARE]
    if dp2:
        args += ['--data-parallel-size','2','--data-parallel-size-local','2','--enable-expert-parallel']
        if not v41:
            if development:
                args += ['--host','127.0.0.1','--port','18001','--distributed-executor-backend','mp',
                         '--gpu-memory-utilization','0.8','--seed','42','--enable-prompt-tokens-details']
            else:
                args += ['--port','8181']
    elif v41:
        args += ['--data-parallel-size','1','--data-parallel-size-local','1','--enable-expert-parallel']
    if v41:
        return args + ['--host','127.0.0.1','--served-model-name','dsv41-w4a8-1017','--port','8020',
            '--no-enable-prefix-caching','--no-async-scheduling','--max-model-len','32768',
            '--max-num-seqs','16','--max-num-batched-tokens','16384','--gpu-memory-utilization','0.9',
            '--block-size','128','--tokenizer-mode','deepseek_v41','--reasoning-parser','deepseek_v41',
            '--tool-call-parser','deepseek_v41','--enable-auto-tool-choice','--safetensors-load-strategy','lazy',
            '--engram-config','{"cpu_offload":true,"dp_shared_memory":false}',
            '--additional-config','{"enable_cpu_binding":true,"enable_shared_expert_dp":true}']
    return args + ['--dtype','bfloat16','--enable-prefix-caching',
            '--async-scheduling','--max-num-seqs','8','--max-model-len','8192',
            '--max-num-batched-tokens','8192','--limit-mm-per-prompt','{"image":1,"video":0}']


def probe_expert_config(tp):
    """Exercise the installed getters on CPU-only configuration objects.

    Every member below is synthetic. No process group, model or communicator
    is constructed. Static observations cannot establish the selected branch.
    """
    import torch
    from vllm.model_executor.layers.fused_moe import config as framework
    from fault_injection.b3 import service_moe

    require(not torch.distributed.is_initialized(), 'PROCESS_GROUP')
    source = Path(service_moe.__file__).resolve()
    installed = metadata.distribution('demoncatpfi').locate_file('fault_injection/b3/service_moe.py')
    require(source == Path(installed).resolve(), 'EXPERT_PACKAGE')
    records = []
    for sp in sorted({1, tp}):
        for slot in range(2 * tp):
            parallel = framework.FusedMoEParallelConfig(
                tp_size=1, tp_rank=0, pcp_size=1, pcp_rank=0,
                dp_size=2, dp_rank=slot // tp, ep_size=2 * tp, ep_rank=slot,
                sp_size=sp, use_ep=True, all2all_backend='allgather_reducescatter',
                enable_eplb=False)
            cfg = framework.FusedMoEConfig(
                num_experts=2 * tp, num_local_experts=1, num_logical_experts=2 * tp,
                experts_per_token=1, hidden_dim=128, intermediate_size=256,
                activation=framework.MoEActivation.from_str('silu'), device='cpu',
                routing_method=framework.RoutingMethodType.Unspecified,
                in_dtype=torch.bfloat16, moe_parallel_config=parallel)
            records.append(service_moe._moe_layout(cfg))
    require(not torch.distributed.is_initialized(), 'PROCESS_GROUP')
    return dict(synthetic=True, initialized_group=False, observed_dispatch=False,
                adapter=hashlib.sha256(source.read_bytes()).hexdigest(),
                framework=hashlib.sha256(Path(framework.__file__).read_bytes()).hexdigest(),
                layouts=records)


def check_cfe(c,recipes,public):
    from dcatpfi_tools.b3_public_names import service_export_names,service_commands
    from dcatpfi_tools.records import section
    names=service_export_names()
    catalogue=service_commands()
    require(len(public)==len(recipes) and {catalogue[n]['internal_name'] for n in public}==set(recipes)
            and set(c.sections())=={section(name) for name in names},'COUNT')
    for name in names:
        s=c[section(name)]
        require(s['mechanism']==name and all(s[op].split()==['dcatpfi-registry',verb,'#mechanism#']
                for op,verb in (('+','enable'),('?','status'),('-','disable'))),'CFE')
    return {name:catalogue[name]['internal_name'] for name in names}


def main():
    # The sealed image probe provides this adjacent helper. Offline argument
    # and receipt review must work from the repository without its tool path.
    from tp8_preflight21 import parsed_config, role_sources
    require(sys.argv[1:] in ([], ['q4'], ['v41'], ['q4-dp2'], ['v41-dp2'], ['q4-tp1-dp2']), 'MODEL')
    development = sys.argv[1:] == ['q4-tp1-dp2']
    v41 = sys.argv[1:] in (['v41'], ['v41-dp2'])
    dp2 = len(sys.argv)>1 and sys.argv[1].endswith('-dp2')
    require(not list(Path('/dev').glob('davinci*')) and 'vllm' not in sys.modules,'ISOLATED')
    eps = [e for d in metadata.distributions() for e in d.entry_points]
    allowed = prepare(os.environ,eps)
    print('Framework plugins',allowed,flush=True)
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
    from fault_injection.b3 import service_worker as worker, service_visual_site, service_admission
    from dcatpfi_tools import service_encoder
    import torch
    import torch_npu
    verify_idle()
    require(callable(service_encoder.encoder_fence) and callable(service_visual_site.candidate),
            'IMPORTS')
    from dcatpfi_tools import service_discovery
    args = read_only_args(v41,dp2,development=development)
    cli = ServeSubcommand()
    parser = FlexibleArgumentParser()
    cli.subparser_init(parser.add_subparsers())
    parsed = parser.parse_args(args)
    cli.validate(parsed)
    parsed.model = parsed.model_tag
    config = AsyncEngineArgs.from_cli_args(parsed)
    extra = {}
    modules = [worker,service_visual_site,service_encoder,service_discovery]
    if dp2:
        from vllm.v1.engine import core_client
        from vllm.distributed import parallel_state
        from dcatpfi_tools import service_replicas,service_transition_evidence
        modules.extend([service_replicas,service_transition_evidence])
        require(callable(getattr(core_client.AsyncMPClient, 'call_utility_all_async', None)) and
                all(callable(getattr(parallel_state, 'get_'+k+'_group', None))
                    for k in ('world','tp','dp','ep')), 'GROUP_API')
        # Supply the neutral discovery profile only while validating the parser.
        os.environ['DCAT_SERVICE_PROFILE']='v41' if v41 else 'q4'
        try:
            service_discovery.validate(parsed)
        finally:
            del os.environ['DCAT_SERVICE_PROFILE']
        require(config.data_parallel_size_local==2 and config.pipeline_parallel_size==1 and
                config.prefill_context_parallel_size==config.decode_context_parallel_size==1
                and not config.enable_dbo, 'GROUP_CONFIG')
        extra['expert_config'] = probe_expert_config(config.tensor_parallel_size)
        extra['dp2']=dict(tp=config.tensor_parallel_size, dp=config.data_parallel_size,
                 ep_expected=2*config.tensor_parallel_size,ep_observed=None,
                 api_argument=getattr(parsed,'api_server_count',None),lb_proven=False,
                 port=parsed.port,engine_invoked=False,weight_revision_proven=False,
                 sources={m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                          for m in (core_client,parallel_state)})
    else:
        service_discovery.validate(parsed)
    if development:
        require(config.tensor_parallel_size == 1 and config.distributed_executor_backend == 'mp'
                and config.gpu_memory_utilization == 0.8 and parsed.host == '127.0.0.1'
                and parsed.port == 18001, 'TP1_ARGUMENTS')
        extra['dp2'].update(development_only=True, effective_sp=None, capacity_proven=False,
                            executor=config.distributed_executor_backend)
    require(config.enforce_eager and config.tensor_parallel_size==(1 if development else 2 if dp2 and not v41 else 8) and
            config.enable_expert_parallel is (v41 or dp2) and config.data_parallel_size==(2 if dp2 else 1) and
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
        extra['cfe_public']=check_cfe(c,worker.RECIPES,roles['public'])
    operators = {k:str(getattr(torch.ops.npu,k).default._schema)
                 for k in ('npu_dynamic_quant','npu_quant_matmul')}
    require(all(hasattr(torch_npu,k) for k in operators) and
            all(k in operators['npu_quant_matmul'] for k in ('x1','x2','scale','pertoken_scale')),
            'OPERATORS')
    verify_idle()
    doc = dict(**extra,software={m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                         for m in modules},
               framework_plugins=allowed,plugin=False,control_started=False,
               versions={k:metadata.version(k) for k in ('vllm','vllm-ascend','torch','torch-npu')},
               roles=roles,argv=args,parsed=result,cfe=len(c.sections()),operators=operators,
               devices_used=False,loaded_model=False,trial=False,qualified=False,
               actual_field_parameters_verified=False, actual_routing_proven=False,
               scope=('Qwen4 development DP2 TP1' if development else ('V4.1 1017 DP2 TP8' if v41 else 'Qwen4 DP2 TP2') if dp2 else
                      ('V4.1 TP8 EP8' if v41 else 'Qwen4 TP8'))+' reference parser and installed static entries only')
    print('STATIC41 '+json.dumps(doc,sort_keys=True))


if __name__=='__main__':
    main()
