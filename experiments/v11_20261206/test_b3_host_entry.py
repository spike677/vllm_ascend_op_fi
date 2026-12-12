import types
import unittest
from dcatpfi_tools.b3_serve import api_components


def modules():
    noop = lambda *args, **kwargs: None
    old = types.SimpleNamespace(**{name: noop for name in
        ('cli_env_setup', 'make_arg_parser', 'FlexibleArgumentParser',
         'validate_parsed_serve_args', 'build_app', 'run_server')})
    entry = types.SimpleNamespace(build_app=noop, run_server=noop)
    return {
        'vllm.entrypoints.openai.api_server': old,
        'vllm.entrypoints.launchers.api_server.entry': entry,
        'vllm.entrypoints.launchers.cli_args': types.SimpleNamespace(make_arg_parser=noop, validate_parsed_serve_args=noop),
        'vllm.entrypoints.serve.utils.api_utils': types.SimpleNamespace(cli_env_setup=noop),
        'vllm.utils.argparse_utils': types.SimpleNamespace(FlexibleArgumentParser=noop)}, old, entry


class HostEntryTests(unittest.TestCase):
    def test_032_official_image_and_api_bytes_are_both_required(self):
        import tempfile, hashlib
        from pathlib import Path
        from unittest.mock import patch
        from dcatpfi_tools import b3_host_entry as h
        table, _, entry = modules()
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', {'DCAT_IMAGE_DIGEST':'unknown'}):
            with self.assertRaisesRegex(ValueError, 'IMAGE_UNREVIEWED'):
                api_components('0.32.0+empty', table.__getitem__)
            with self.assertRaisesRegex(ValueError, 'VERSION_UNREVIEWED'):
                api_components('0.32.0+other', table.__getitem__)
            root = Path(tmp)
            with patch.object(h, 'V1_032_FILES', {'app.py':hashlib.sha256(b'ok').hexdigest()}), patch(
                    'importlib.util.find_spec',return_value=types.SimpleNamespace(origin=str(root/'__init__.py'))):
                for image in h.V1_032_IMAGES:
                    with patch.dict('os.environ', {'DCAT_IMAGE_DIGEST':image}):
                        (root/'app.py').write_bytes(b'changed')
                        with self.assertRaisesRegex(ValueError, 'SOURCE_CHANGED'):
                            api_components('0.32.0+empty', table.__getitem__)
                        (root/'app.py').write_bytes(b'ok')
                        self.assertIs(api_components('0.32.0+empty', table.__getitem__)[0], entry)

    def test_026_preserves_original_functions_and_protocol(self):
        table, old, _ = modules(); calls = []
        def load(name): calls.append(name); return table[name]
        result = api_components('0.26.0+empty', load)
        self.assertIs(result[0], old)
        for value, name in zip(result[1:5], ('cli_env_setup', 'make_arg_parser', 'FlexibleArgumentParser', 'validate_parsed_serve_args')):
            self.assertIs(value, getattr(old, name))
        self.assertEqual(result[-1], 'vllm.entrypoints.openai.engine.protocol')
        self.assertEqual(calls, ['vllm.entrypoints.openai.api_server'])

    def test_030_uses_actual_factory_and_matching_protocol(self):
        table, old, entry = modules(); calls = []
        def load(name): calls.append(name); return table[name]
        result = api_components('0.30.0+empty', load)
        self.assertIs(result[0], entry); self.assertIsNot(result[0], old)
        self.assertEqual(result[-1], 'vllm.entrypoints.serve.engine.protocol')
        self.assertNotIn('vllm.entrypoints.openai.api_server', calls)

    def test_unreviewed_version_rejected_without_imports(self):
        for version in ('0.29.0', '0.30.1', '0.30.0rc1', 'unknown'):
            with self.subTest(version=version):
                calls = []
                with self.assertRaisesRegex(ValueError, 'B3_HOST_RUNTIME_VERSION_UNREVIEWED'):
                    api_components(version, lambda name: calls.append(name))
                self.assertEqual(calls, [])

    def test_import_failure_is_not_retried_with_other_version(self):
        calls = []; failure = ImportError('actual entry dependency unavailable')
        def load(name): calls.append(name); raise failure
        with self.assertRaises(ImportError) as caught:
            api_components('0.30.0', load)
        self.assertIs(caught.exception, failure)
        self.assertEqual(calls, ['vllm.entrypoints.launchers.api_server.entry'])

    def test_missing_selected_component_does_not_fallback(self):
        table, old, _ = modules()
        del table['vllm.entrypoints.launchers.cli_args'].make_arg_parser
        with self.assertRaises(AttributeError): api_components('0.30.0', table.__getitem__)
        old.make_arg_parser = None
        with self.assertRaisesRegex(ValueError, 'B3_HOST_API_ENTRY_UNPROVEN'):
            api_components('0.26.0', table.__getitem__)

    def test_noncallable_actual_application_factory_rejected(self):
        table, _, entry = modules(); entry.build_app = None
        with self.assertRaisesRegex(ValueError, 'B3_HOST_API_ENTRY_UNPROVEN'):
            api_components('0.30.0', table.__getitem__)


if __name__ == '__main__':
    unittest.main()
