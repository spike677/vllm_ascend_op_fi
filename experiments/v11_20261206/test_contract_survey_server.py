import os
import types
import unittest
from unittest.mock import patch
from contract_survey_server import validate, EXTENSION


class ServerTests(unittest.TestCase):
    def test_tp8_ep_readonly_is_allowed_with_explicit_members(self):
        args = types.SimpleNamespace(host='127.0.0.1', worker_extension_cls=EXTENSION,
                                     tensor_parallel_size=8, enable_expert_parallel=True)
        with patch.dict(os.environ, {'DCAT_CONTRACT_SURVEY_AUTHORITY': 'dedicated-readonly-only'}, clear=True):
            result = validate(args, list(range(8)))
            self.assertFalse(result['injection_allowed'])
            for members in ([0, 1], [0] * 8, None):
                with self.assertRaisesRegex(ValueError, 'EXPLICIT_TP_MEMBERS'):
                    validate(args, members)

    def test_injection_bootstrap_and_external_host_rejected(self):
        args = types.SimpleNamespace(host='127.0.0.1', worker_extension_cls=EXTENSION, tensor_parallel_size=2)
        with patch.dict(os.environ, {'DCAT_CONTRACT_SURVEY_AUTHORITY': 'dedicated-readonly-only',
                                    'DCAT_B3_PILOT_AUTHORITY': 'dedicated-development-only'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'MUST_NOT_INSTALL_INJECTION_RUNTIME'):
                validate(args, [0, 1])
        args.host = '0.0.0.0'
        with self.assertRaisesRegex(ValueError, 'LOOPBACK'):
            validate(args, [0, 1])

    def test_routes_with_real_fastapi_annotation_resolution(self):
        try:
            from fastapi import FastAPI
        except ImportError:
            self.skipTest('Requires serving dependencies; run in no-device image')
        from contract_survey_server import install
        api = types.SimpleNamespace(build_app=lambda: FastAPI())
        install(api, [0, 1])
        app = api.build_app()
        paths = {r.path for r in app.routes}
        self.assertIn('/v11/contracts', paths)
        self.assertIn('/v11/contracts/capture/{action}', paths)

    def test_prebuilt_vllm_middleware_stack_and_streaming_rejection(self):
        try:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest('Requires serving dependencies; run in no-device image')
        from contract_survey_server import install
        app=FastAPI()
        @app.post('/v1/completions')
        async def completion(body:dict):return {'seen':body['prompt']}
        app.middleware_stack=app.build_middleware_stack()
        api=types.SimpleNamespace(build_app=lambda:app)
        install(api,[0,1]);api.build_app()
        with TestClient(app) as client:
            response=client.post('/v1/completions',json={'prompt':'actual'})
            self.assertEqual(response.json(),{'seen':'actual'})
            self.assertEqual(client.post('/v1/completions',json={'prompt':'x','stream':True}).status_code,400)
