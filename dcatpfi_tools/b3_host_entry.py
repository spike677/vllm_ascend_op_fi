"""Reviewed host entry selection; this does not establish Worker compatibility."""
import importlib

from fault_injection.b3.service_profiles import QWEN4_VLLM_VERSION, V41_VLLM_VERSION


def api_components(version=None, import_module=None, *, allow_readonly_032=False, allow_service_032=False):
    if version is None:
        from importlib.metadata import version as installed_version
        version = installed_version('vllm')
    load = import_module or importlib.import_module
    from .frozen_identity import version_label
    label = version_label(version)
    # API dispatch only. A development build includes its source revision.
    upstream = label['public'] if label['local'] in (None,'empty') else label['normalized']
    if upstream == '0.1.dev1':raise ValueError('B3_HOST_RUNTIME_VERSION_UNREVIEWED:' + version)
    if upstream == '0.26.0':
        api = load('vllm.entrypoints.openai.api_server')
        parts = (api, api.cli_env_setup, api.make_arg_parser,
                 api.FlexibleArgumentParser, api.validate_parsed_serve_args)
        protocol = 'vllm.entrypoints.openai.engine.protocol'
    elif (upstream == '0.30.0' or upstream == version_label(QWEN4_VLLM_VERSION)['normalized']
          or ((allow_readonly_032 or allow_service_032) and upstream == V41_VLLM_VERSION)):
        api = load('vllm.entrypoints.launchers.api_server.entry')
        qwen4 = upstream == version_label(QWEN4_VLLM_VERSION)['normalized']
        cli = load('vllm.entrypoints.common.cli_args' if qwen4
                   else 'vllm.entrypoints.launchers.cli_args')
        utils = load('vllm.entrypoints.common.startup' if qwen4
                     else 'vllm.entrypoints.serve.utils.api_utils')
        parser = load('vllm.utils.argparse_utils')
        parts = (api, utils.cli_env_setup, cli.make_arg_parser,
                 parser.FlexibleArgumentParser, cli.validate_parsed_serve_args)
        protocol = 'vllm.entrypoints.serve.engine.protocol'
    else:
        raise ValueError('B3_HOST_RUNTIME_VERSION_UNREVIEWED:' + version)
    if not all(callable(p) for p in (*parts[1:], api.build_app, api.run_server)):
        raise ValueError('B3_HOST_API_ENTRY_UNPROVEN')
    return (*parts, protocol)
