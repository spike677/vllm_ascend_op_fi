import types
import unittest
from contract_survey_server import api_components


class LauncherTests(unittest.TestCase):
    def test_readonly_command_preserves_original_inference_arguments(self):
        from prepare_contract_launch import prepare
        args=['python','-m','vllm.entrypoints.openai.api_server','--model','/actual/v4',
              '--tensor-parallel-size','8','--enable-expert-parallel','--max-model-len','4096',
              '--max-num-seqs','1','--host','0.0.0.0','--port=19350','--worker-extension-cls','old.Extension']
        result=prepare(args,'/kit',list(range(8)),19374)
        self.assertEqual(result['preserved_inference_arguments'],args[3:12])
        self.assertNotIn('old.Extension',result['command'])
        self.assertFalse(result['injection_allowed'])
        with self.assertRaisesRegex(ValueError,'NOT_SHELL_TEXT'):
            prepare(['bash','-c','source old.sh; vllm serve /model'],'/kit',[0,1],19374)

    def test_026_keeps_original_callables(self):
        fields = ('cli_env_setup','make_arg_parser','FlexibleArgumentParser','validate_parsed_serve_args')
        old = types.SimpleNamespace(**{name: (lambda: None) for name in fields})
        calls=[]
        def load(name):
            calls.append(name);return old
        result=api_components(load)
        self.assertIs(result[0],old)
        self.assertEqual(result[1:],tuple(getattr(old,name) for name in fields))
        self.assertEqual(calls,['vllm.entrypoints.openai.api_server'])

    def test_030_patches_actual_entry_not_compatibility_reexport(self):
        noop=lambda: None
        entry=types.SimpleNamespace(build_app=noop,run_server=noop)
        modules={
            'vllm.entrypoints.openai.api_server':types.SimpleNamespace(build_app=noop,run_server=noop),
            'vllm.entrypoints.launchers.api_server.entry':entry,
            'vllm.entrypoints.launchers.cli_args':types.SimpleNamespace(make_arg_parser=noop,validate_parsed_serve_args=noop),
            'vllm.entrypoints.serve.utils.api_utils':types.SimpleNamespace(cli_env_setup=noop),
            'vllm.utils.argparse_utils':types.SimpleNamespace(FlexibleArgumentParser=noop)}
        self.assertIs(api_components(modules.__getitem__)[0],entry)
        del modules['vllm.entrypoints.launchers.cli_args']
        with self.assertRaises(KeyError):api_components(modules.__getitem__)


if __name__=='__main__':unittest.main()
