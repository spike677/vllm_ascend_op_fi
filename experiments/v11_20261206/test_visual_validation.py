import types
import unittest
from unittest.mock import AsyncMock
from dcatpfi_tools.b3_visual_validation import prepare

class VisualTemplateTests(unittest.TestCase):
    def test_only_explicit_false_chat_template_is_admitted(self):
        import tempfile,pathlib,json,hashlib
        from dcatpfi_tools.b3_validation_requests import ValidationRequests
        for options in ({'enable_thinking':False},{'enable_thinking':True},{'enable_thinking':0},{'other':False},False):
            body=dict(model='m',messages=[dict(role='user',content=[dict(type='image_url',image_url={'url':'data:test'})])],
                max_tokens=4,seed=42,temperature=0,chat_template_kwargs=options)
            raw=json.dumps(dict(schema='dcat.inject-validation.v1',profiles={'vision':dict(request=body,endpoint='chat',timeout_seconds=120)},recipes={'n':'vision'})).encode()
            with tempfile.TemporaryDirectory() as d:
                p=pathlib.Path(d)/'request.json';p.write_bytes(raw)
                if type(options) is dict and options.get('enable_thinking','missing') is False:
                    self.assertEqual(ValidationRequests(p,hashlib.sha256(raw).hexdigest(),None).plan('n')['request'],body)
                else:
                    with self.assertRaisesRegex(ValueError,'OPTIONS_UNREVIEWED'):ValidationRequests(p,hashlib.sha256(raw).hexdigest(),None)

class VisualValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_image_and_exclusive_gate_reset_encoder(self):
        engine=types.SimpleNamespace(reset_encoder_cache=AsyncMock())
        gate=types.SimpleNamespace(closing=True,inflight=0)
        image={'messages':[{'content':[{'type':'image_url','image_url':{'url':'data:test'}}]}]}
        await prepare(engine,gate,{'prompt':'text'});engine.reset_encoder_cache.assert_not_awaited()
        await prepare(engine,gate,image);engine.reset_encoder_cache.assert_awaited_once()
        for closing,inflight in [(False,0),(True,1)]:
            with self.assertRaisesRegex(ValueError,'EXCLUSIVE'):
                await prepare(engine,types.SimpleNamespace(closing=closing,inflight=inflight),image)
        with self.assertRaisesRegex(ValueError,'UNAVAILABLE'):await prepare(object(),gate,image)
        engine.reset_encoder_cache.side_effect=RuntimeError('reset failed')
        with self.assertRaisesRegex(RuntimeError,'reset failed'):await prepare(engine,gate,image)
