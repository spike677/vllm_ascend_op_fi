"""Exercise installed host selection and real app/protocols without a model/device."""
import asyncio
import contextlib
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch


async def exercise(app, host, error_type):
    import httpx
    class Gate:
        quarantined = False
        inflight = 0
        @contextlib.asynccontextmanager
        async def request(self):
            yield
    class Control:
        def __init__(self, *args, **kwargs):
            self.gate = Gate(); self.mode = 'daily'
            self.catalogue = [{'value': {'model_step_observer': False}}]
        async def bootstrap(self):
            pass
    class Result:
        def model_dump(self):
            return {'choices': [{'index': 0, 'text': 'no-device response', 'finish_reason': 'length'}]}
    class Engine:
        reject = False
        async def collective_rpc(self, method, args):
            assert method == 'demoncat_b3' and args == ('group', {})
            return [{'rank': r, 'ok': True, 'value': {'members': [0, 1]}} for r in (0, 1)]
        async def create_completion(self, request, raw_request):
            if self.reject:
                return error_type(error={'message': 'no-device rejection', 'type': 'BadRequestError', 'param': None, 'code': 400})
            return Result()
        async def create_chat_completion(self, request, raw_request):
            return await self.create_completion(request, raw_request)
    engine = Engine()
    app.state.engine_client = engine
    app.state.openai_serving_completion = engine
    app.state.openai_serving_chat = engine
    with patch.object(host, 'VerifiedControl', Control), patch.dict(os.environ, {'DCAT_B3_PORT': '18974'}):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            result = {}
            for path, request in (
                ('/v1/completions', {'model': 'acceptance', 'prompt': 'test', 'max_tokens': 4}),
                ('/v1/chat/completions', {'model': 'acceptance', 'messages': [{'role': 'user', 'content': 'test'}], 'max_tokens': 4})):
                engine.reject = False
                response = await client.post(path, json=request)
                assert response.status_code == 200, response.text
                engine.reject = True
                rejected = await client.post(path, json=request)
                assert rejected.status_code == 400, rejected.text
                assert rejected.json()['error']['message'] == 'no-device rejection'
                result[path] = {'success': response.status_code, 'error': rejected.status_code, 'real_error_type': error_type.__module__+'.'+error_type.__qualname__}
            assert (await client.get('/b3/readiness')).status_code == 200
            result['readiness'] = 200
            return result


def main():
    argv_path, output = map(Path, sys.argv[1:3])
    result = dict(status='FAILED', model_loaded=False, inference_executed=False, devices=False,
                  arguments_sha256=hashlib.sha256(argv_path.read_bytes()).hexdigest())
    try:
        from dcatpfi_tools import b3_serve as host
        assert '/site-packages/' in host.__file__ and '/candidate/' not in host.__file__
        result['host_source_sha256'] = hashlib.sha256(Path(host.__file__).read_bytes()).hexdigest()
        result['vllm_version'] = importlib.metadata.version('vllm')
        api, setup, make_parser, parser_type, validate, protocol = host.api_components()
        setup()
        parser = make_parser(parser_type(description='ca65 host preflight'))
        argv = json.loads(argv_path.read_bytes())
        args = parser.parse_args(argv); validate(args)
        try:
            parser.parse_args(argv + ['--dcat-unknown-option'])
        except SystemExit as error:
            assert error.code == 2
            result['unknown_option_exit'] = 2
        else:
            raise AssertionError('UNKNOWN_ARGUMENT_ACCEPTED')
        result['selected_entry'] = api.__name__
        result['error_protocol'] = protocol
        result['sources'] = {}
        for obj in (api, setup, make_parser, validate, parser_type, importlib.import_module(protocol)):
            path = Path(inspect.getfile(obj))
            result['sources'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        original = api.build_app
        host.install(api, error_protocol=protocol)
        callers = [name for name, obj in vars(api).items() if inspect.isfunction(obj)
                   and obj.__globals__ is api.__dict__ and name != 'build_app'
                   and 'build_app(' in inspect.getsource(obj)]
        assert callers, 'REAL_FACTORY_CALLER_NOT_FOUND'
        result['actual_factory_callers'] = callers
        assert api.build_app is not original
        parameters = inspect.signature(original).parameters
        kwargs = {'supported_tasks': ('generate',)} if 'supported_tasks' in parameters else {}
        app = api.build_app(args, **kwargs)
        paths = [getattr(route, 'path', None) for route in app.router.routes]
        assert paths[:4] == ['/b3/control', '/b3/readiness', '/v1/completions', '/v1/chat/completions'], paths[:4]
        result['routes_first'] = paths[:4]
        result['asgi'] = asyncio.run(exercise(app, host, importlib.import_module(protocol).ErrorResponse))
        api.build_app = original
        result['status'] = 'PASSED'
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result))
    raise SystemExit(result['status'] != 'PASSED')


if __name__ == '__main__':
    main()
