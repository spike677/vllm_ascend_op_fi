"""No-device argument parsing only; never creates EngineArgs or starts a model."""
import hashlib
import importlib.util
import inspect
import json
import sys
import traceback
from pathlib import Path


def main():
    arguments, output = map(Path, sys.argv[1:3])
    native_030 = sys.argv[3:] == ['--runtime-entry-030']
    assert not sys.argv[3:] or native_030
    argv = json.loads(arguments.read_bytes())
    result = dict(schema='dcat.launch-argument-preflight.v1', devices=False,
                  model_loaded=False, inference_executed=False,
                  arguments_sha256=hashlib.sha256(arguments.read_bytes()).hexdigest(),
                  status='NOT_PARSED')
    for name in ('fault_injection', 'dcatpfi_tools', 'demoncat'):
        spec = importlib.util.find_spec(name)
        paths = list(spec.submodule_search_locations or []) if spec else []
        assert paths and all('/site-packages/' in p and '/candidate/' not in p for p in paths), name
        result.setdefault('installed_paths', {})[name] = paths
    try:
        from vllm.entrypoints.openai import api_server
        result['legacy_api_attributes'] = {k: hasattr(api_server, k) for k in
            ('cli_env_setup', 'FlexibleArgumentParser', 'make_arg_parser', 'validate_parsed_serve_args', 'build_app', 'run_server')}
        if native_030:
            from vllm.entrypoints.launchers.api_server import entry
            from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
            from vllm.utils.argparse_utils import FlexibleArgumentParser
            result['actual_app_factory'] = dict(module=entry.build_and_serve.__module__,
                factory_global_is_entry=entry.build_and_serve.__globals__ is entry.__dict__,
                legacy_module_is_entry=api_server is entry)
            result['runtime_sources'] = {}
            for value in (entry.build_and_serve, make_arg_parser, validate_parsed_serve_args):
                path = Path(inspect.getsourcefile(value))
                result['runtime_sources'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            make_arg_parser = api_server.make_arg_parser
            validate_parsed_serve_args = api_server.validate_parsed_serve_args
            FlexibleArgumentParser = api_server.FlexibleArgumentParser
        parser = make_arg_parser(FlexibleArgumentParser(description='No-device launch preflight'))
        parsed = parser.parse_args(argv)
        validate_parsed_serve_args(parsed)
        result['status'] = 'ARGUMENTS_PARSED_ONLY'
        fields = ('tensor_parallel_size', 'dtype', 'quantization', 'enforce_eager',
                  'enable_prefix_caching', 'async_scheduling', 'enable_chunked_prefill',
                  'max_num_batched_tokens', 'max_model_len', 'max_num_seqs',
                  'worker_extension_cls', 'block_size', 'seed', 'limit_mm_per_prompt')
        result['parsed'] = {k: getattr(parsed, k) for k in fields}
        try:
            parser.parse_args(argv + ['--dcat-unknown-option'])
        except SystemExit as error:
            assert error.code == 2
            result['unknown_option_rejected'] = True
        else:
            raise AssertionError('UNKNOWN_ARGUMENT_NOT_REJECTED')
    except (Exception, SystemExit) as error:
        result.update(status='ARGUMENT_PARSING_UNPROVEN', error=repr(error), traceback=traceback.format_exc())
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'devices', 'model_loaded', 'inference_executed')}))


if __name__ == '__main__':
    main()
