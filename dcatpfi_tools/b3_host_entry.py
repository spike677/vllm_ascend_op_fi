"""Reviewed host entry selection; this does not establish Worker compatibility."""
import importlib

QWEN4_VLLM_VERSION = '0.1.dev1+g65ada0c40.empty'


V1_032_IMAGES = ('sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1',
 'sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c')
V1_032_FILES = {'entrypoints/launchers/api_server/entry.py': '0630e130bff19e36d7296194072403bcb730586226770101c741a10674cb4f69',
 'entrypoints/launchers/app.py': 'edb09bc78527440a037fd077b11e98971c7376a9380afe7e918c8c0d1ad88ec2',
 'entrypoints/launchers/cli_args.py': '76221e2c10a0c5cffb7820a25c176a436777eb2008737cc5b1effaa014ebad28',
 'entrypoints/rl/online/api_router.py': '3a894fa5e46a0651dff6c610b7f7504f52c55f02120bc1be8051a0d0bbfbf207',
 'entrypoints/serve/dev/rpc/api_router.py': '713774687e0132ad62421c3620d5fa799f59418bbbf3597255645f811d72e902',
 'entrypoints/serve/engine/protocol.py': '9d865d7006ed6ede3417f75444f8b5dcd82769165e703b140b45ed639d0c16a4',
 'entrypoints/serve/utils/api_utils.py': 'ffb5e08c2b6cf6d0402c6ba31d0d05e53eb7e9e8c13b29700e84a4bfada420ba',
 'utils/argparse_utils.py': 'd1330ebc9e8fc4ef0ff03a985b8bbf2551ca10780d427a830465a97253558a78'}


def check_032_host(image, root):
    import hashlib
    if image not in V1_032_IMAGES:
        raise ValueError('B3_HOST_032_IMAGE_UNREVIEWED')
    for name, digest in V1_032_FILES.items():
        file = root / name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError('B3_HOST_032_SOURCE_CHANGED:' + name)


def api_components(version=None, import_module=None, *, allow_readonly_032=False):
    if version is None:
        from importlib.metadata import version as installed_version
        version = installed_version('vllm')
    load = import_module or importlib.import_module
    upstream = version.split('+', 1)[0]
    reviewed_032 = version == '0.32.0+empty' and not allow_readonly_032
    if reviewed_032:
        import os
        from pathlib import Path
        from importlib.util import find_spec
        image = os.environ.get('DCAT_IMAGE_DIGEST')
        if image not in V1_032_IMAGES:
            raise ValueError('B3_HOST_032_IMAGE_UNREVIEWED')
        check_032_host(image, Path(find_spec('vllm').origin).resolve().parent)
    if upstream == '0.26.0':
        api = load('vllm.entrypoints.openai.api_server')
        parts = (api, api.cli_env_setup, api.make_arg_parser,
                 api.FlexibleArgumentParser, api.validate_parsed_serve_args)
        protocol = 'vllm.entrypoints.openai.engine.protocol'
    elif (upstream == '0.30.0' or version == QWEN4_VLLM_VERSION
          or reviewed_032 or (allow_readonly_032 and upstream == '0.32.0')):
        api = load('vllm.entrypoints.launchers.api_server.entry')
        qwen4 = version == QWEN4_VLLM_VERSION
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
