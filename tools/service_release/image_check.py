"""Run once inside an offline ARM64 reference image. No device or service needed."""
import hashlib
from importlib import import_module, metadata, util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def require(ok, failure):
    if not ok:
        raise ValueError('IMAGE_CHECK_' + failure)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_sources(previous):
    files = {}
    for name, ref in previous.items():
        if name == 'libfla_npu_stable.so':
            root, = map(Path, util.find_spec('fla_npu').submodule_search_locations)
            matches = [root/name]
        else:
            pkg, *parts = name.split('.')
            roots = util.find_spec(pkg).submodule_search_locations
            paths = {Path(p).joinpath(*parts).with_suffix('.py').resolve() for p in roots}
            paths.update(Path(p).joinpath(*parts, '__init__.py').resolve() for p in roots)
            matches = sorted(p for p in paths if p.is_file())
        digest = sha(matches[0]) if len(matches)==1 else None
        files[name] = dict(path=str(matches[0]) if digest else None, sha256=digest,
                           prior=ref['sha256'], unchanged=bool(digest and digest==ref['sha256']),
                           prior_matched=ref['matched'])
    return files


def installed_readers(profile):
    """Read the deployed semantic specialization, not the unbound default."""
    from dcatpfi_tools.b3_public_names import service_public_names
    from fault_injection.b3 import service_catalogue
    from fault_injection.b3.service_catalogue import CONTRACTS, describe, model_contract
    require(profile in ('q4', 'v41'), 'PROFILE')
    public = {k:v['internal_name'] for k,v in service_public_names().items()
              if v['internal_name'] in CONTRACTS}
    require(len(public)==len(CONTRACTS) and set(public.values())==set(CONTRACTS), 'PUBLIC_ROUTES')
    readers = {}
    for name, key in public.items():
        base = CONTRACTS[key]
        contract = model_contract(base, profile)
        view = describe(key, profile)
        # Older archives have no PCP contract. When present, the restore step
        # shares the destination Role and reads the runner's restore edge.
        if key == getattr(service_catalogue, 'PCP_NAME', None):
            from fault_injection.b3.bindings.registry import REGISTRY
            matches = [edge.reader for edge in REGISTRY
                       if edge.role == contract.role.key and edge.scope == 'runner'
                       and 'pcp_restore' in edge.names]
            require(contract.mode == 'pcp_padding' and len(matches) == 1, 'PCP_READER')
            reader = matches[0]
        else:
            reader = contract.role.reader(profile)
        require(contract.version == view['semantic_version'] and contract.mode == view['mode']
                and reader == view['consumer'], 'ROLE_CONTRACT')
        readers[name] = dict(internal=key, version=contract.version, role=contract.role.key,
                             expected_reader=view['consumer'], base_version=base.version)
    return readers


def report_catalogue():
    from dcatpfi_tools.service_install import installed_files
    roles = {name:installed_readers(name) for name in ('q4','v41')}
    print(json.dumps(dict(implementation=installed_files()['sha256'], roles=roles), sort_keys=True))


def run_checks():
    require(sys.flags.isolated and not os.environ.get('PYTHONPATH'), 'IMPORT_PATH')
    require(not list(Path('/dev').glob('davinci*')) and 'vllm' not in sys.modules, 'DEVICE')
    here = Path(__file__).resolve().parent
    target = json.loads((here/'reference.json').read_bytes())
    key = sys.argv[1]
    ref = target['images'][key]
    v41 = key.startswith('v')
    profile = 'v41' if v41 else 'q4'
    tp = 8 if v41 else 2
    from dcatpfi_tools.service_install import installed_files, check_owners
    dist = check_owners()
    need_entries = {k.split(':')[1] for k in target['entrypoints']}
    require(len(dist.entry_points) == len(need_entries) == 2 and
            {x.value for x in dist.entry_points} == set(target['entrypoints'])
            and all(x.group=='console_scripts' for x in dist.entry_points), 'COMMANDS')
    require(installed_files()['sha256']==target['implementation'], 'INSTALLATION')
    # Only the inspection program and tests need this directory, never the wheel.
    require(not any((here/name).exists() for name in ('fault_injection','dcatpfi_tools','demoncat')), 'SHADOW')
    sys.path.append(str(here))
    import static_image as static
    plugins = static.prepare(os.environ, [e for d in metadata.distributions() for e in d.entry_points])
    require(not any(e.name == 'dcatpfi_service' for e in
                    metadata.entry_points(group='vllm.general_plugins')), 'PLUGIN')
    require(sha(Path('/model/config.json')) == ref['config'], 'REFERENCE_CONFIG')
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
    from vllm.v1.engine import core_client
    from vllm.distributed import parallel_state
    from dcatpfi_tools import service_discovery
    from fault_injection.b3 import service_worker, service_projection_plan, service_admission
    from fault_injection.b3.service_catalogue import CONTRACTS
    import torch
    import torch_npu
    static.verify_idle()
    require(callable(getattr(core_client.AsyncMPClient, 'call_utility_all_async', None)) and
            all(callable(getattr(parallel_state, 'get_'+k+'_group', None))
                for k in ('world','tp','dp','ep')), 'GROUP_API')
    args = static.read_only_args(v41, dp2=True) + ['--api-server-count','1']
    parser = FlexibleArgumentParser()
    cli = ServeSubcommand()
    cli.subparser_init(parser.add_subparsers())
    parsed = parser.parse_args(args)
    cli.validate(parsed)
    parsed.model = parsed.model_tag
    config = AsyncEngineArgs.from_cli_args(parsed)
    require(config.tensor_parallel_size == tp and config.data_parallel_size == 2
            and config.data_parallel_size_local==2 and config.enable_expert_parallel
            and parsed.api_server_count == 1 and config.enforce_eager and not config.enable_dbo
            and config.pipeline_parallel_size == config.prefill_context_parallel_size ==
                config.decode_context_parallel_size == 1 and not config.language_model_only
            and config.max_num_seqs == (16 if v41 else 8)
            and config.enable_prefix_caching is (not v41) and config.async_scheduling is (not v41), 'PARSE')
    os.environ['DCAT_SERVICE_PROFILE'] = profile
    try:
        service_discovery.validate(parsed)
    finally:
        del os.environ['DCAT_SERVICE_PROFILE']
    from tp8_preflight21 import parsed_config
    parsed_role = parsed_config(v41)
    if v41:
        from v41_roles45 import installed
        full = installed(Path('/model'))
        require(full['reference_match'] and not full['actual_routing_proven']
                and not full['bound'] and full['metadata']['config.json']==ref['config'], 'REFERENCE_1017')
        parsed_role['full'] = full
    api = {}
    for entry in target['required_classes']:
        module, symbol = entry.split(':')
        obj = import_module(module)
        require(callable(getattr(obj,symbol,None)), 'ENTRY_'+entry)
        api[entry] = sha(Path(obj.__file__))
    manifest, plan = service_projection_plan.installed()
    require(manifest == target['plan'], 'PROJECTION_PLAN')
    readers = installed_readers(profile)
    require(set(service_worker.RECIPES) == set(CONTRACTS), 'WORKER_ROUTES')
    for key_name in CONTRACTS:
        try:
            service_admission.permit(key_name,None,0,(),{})
        except ValueError as exc:
            require(str(exc)=='SERVICE_READ_ONLY', 'NO_AUTHORITY')
        else:
            raise ValueError('UNEXPECTED_AUTHORITY')
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'registry.cfe'
        subprocess.run(['dcatpfi-registry','export-cfe','--output',str(path)],check=True)
        require(sha(path)==target['cfe'], 'CFE')
        subprocess.run(['dcat','--help'],check=True,stdout=subprocess.DEVNULL)
    operators = {k:str(getattr(torch.ops.npu,k).default._schema) for k in ref['operators']}
    require(operators == ref['operators'] and all(hasattr(torch_npu,k) for k in operators), 'OPERATORS')
    expert = static.probe_expert_config(tp)
    sources = inspect_sources(ref['files'])
    static.verify_idle()
    info = installed_files()
    require(info['sha256']==target['implementation'] and not torch.distributed.is_initialized(), 'RUNTIME')
    return dict(key=key, image=ref['image'], wheel=target['wheel'], version=dist.version,
                implementation=info['sha256'], actual_imports=info['loaded'], plugins=plugins,
                classes=api, plan=manifest, plan_variants=len(plan['contracts']), cfe=target['cfe'],
                versions={k:metadata.version(k) for k in ('vllm','vllm-ascend','torch','torch-npu')},
                parsed=parsed_role, argv=args, api=parsed.api_server_count, tp=tp, dp=2, ep_expected=2*tp,
                experts=expert, sources=sources, readers=readers, operators=operators,
                group_sources={m.__name__:sha(Path(m.__file__)) for m in (core_client,parallel_state)},
                reference='1017 0.32' if v41 else 'Qwen4 reference',
                actual_field_parameters_verified=False, actual_routing_proven=False,
                engines_started=False, loaded_model=False, trial=False, bound=False,
                qualification_granted=False, devices_used=False)


def posix():
    # These two legacy unit tests use temporary files with mock owners.
    # Run separately so the framework probe always starts in a new interpreter.
    here = Path(__file__).resolve().parent
    require(not any((here/name).exists() for name in ('fault_injection','dcatpfi_tools','demoncat')), 'SHADOW')
    sys.path.append(str(here))
    names = json.loads((here/'reference.json').read_bytes())['posix']
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and not result.skipped and result.testsRun==len(names), 'POSIX')
    print('POSIX_PASS '+json.dumps(names))


if __name__ == '__main__':
    if sys.argv[1:] == ['--catalogue']:
        report_catalogue()
    elif sys.argv[1:] == ['--posix']:
        posix()
    else:
        print('CHECKED_IMAGE ' + json.dumps(run_checks(), sort_keys=True, allow_nan=False))
