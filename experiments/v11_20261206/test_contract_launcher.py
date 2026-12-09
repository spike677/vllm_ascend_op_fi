import types
import unittest
import tempfile
import pathlib
import json
import os
import subprocess
import sys
from unittest.mock import patch
from contract_survey_server import api_components


class LauncherTests(unittest.TestCase):
    def test_readonly_command_preserves_original_inference_arguments(self):
        from prepare_contract_launch import prepare
        args=['python','-m','vllm.entrypoints.openai.api_server','--model','/actual/v4',
              '--tensor-parallel-size','8','--enable-expert-parallel','--max-model-len','4096',
              '--max-num-seqs','1','--host','0.0.0.0','--port=19350','--worker-extension-cls','old.Extension']
        with patch('readonly_launch_identity.identity',return_value=dict(image_digest='sha256:'+'a'*64,
                   model_artifact_manifest_sha256='b'*64)):
            result=prepare(args,'/kit',list(range(8)),19374,image_inspect='image.json',model_manifest='model.json')
        self.assertEqual(result['preserved_inference_arguments'],args[3:12])
        self.assertNotIn('old.Extension',result['command'])
        self.assertFalse(result['injection_allowed'])
        with self.assertRaisesRegex(ValueError,'NOT_SHELL_TEXT'):
            prepare(['bash','-c','source old.sh; vllm serve /model'],'/kit',[0,1],19374)

    def test_identity_and_pythonpath_reach_a_fresh_child_interpreter(self):
        from readonly_launch_identity import model_manifest
        from prepare_contract_launch import prepare
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);model=root/'model';model.mkdir();kit=root/'kit';kit.mkdir()
            (model/'config.json').write_text('{}');(model/'weights.bin').write_bytes(b'actual-test-weight')
            manifest=root/'model.json';manifest.write_text(json.dumps(model_manifest(model)))
            image=root/'image.json';image.write_text(json.dumps([dict(Id='sha256:'+'a'*64,RepoDigests=[])]))
            (kit/'only_from_kit.py').write_text('VALUE=42\n')
            args=['--model',str(model),'--tensor-parallel-size','2']
            with patch.dict(os.environ,{'PYTHONPATH':'existing-cann-path'}):
                result=prepare(args,str(kit),[0,1],19374,image_inspect=image,model_manifest=manifest)
            self.assertEqual(result['environment']['PYTHONPATH'].split(os.pathsep),[str(kit),'existing-cann-path'])
            self.assertTrue(result['command_shell'].startswith('env '))
            self.assertIn('PYTHONPATH='+result['environment']['PYTHONPATH'],result['command'])
            env=dict(os.environ,**result['environment'])
            child=subprocess.run([sys.executable,'-P','-c','import only_from_kit,os;print(only_from_kit.VALUE,os.environ["DCAT_IMAGE_DIGEST"])'],
                                 cwd=root,env=env,capture_output=True,text=True,check=True)
            self.assertIn('42 sha256:'+'a'*64,child.stdout)
            with self.assertRaisesRegex(ValueError,'IMAGE_INSPECT_AND_MODEL_MANIFEST_REQUIRED'):
                prepare(args,str(kit),[0,1],19374)
            bad=json.loads(manifest.read_text());bad['root']=str(root/'different-model');manifest.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'MODEL_MANIFEST_ROOT'):
                prepare(args,str(kit),[0,1],19374,image_inspect=image,model_manifest=manifest)

    def test_026_keeps_original_callables(self):
        fields = ('cli_env_setup','make_arg_parser','FlexibleArgumentParser','validate_parsed_serve_args')
        old = types.SimpleNamespace(**{name: (lambda: None) for name in (*fields,'build_app','run_server')})
        calls=[]
        def load(name):
            calls.append(name);return old
        result=api_components(load, version="0.26.0")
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
        self.assertIs(api_components(modules.__getitem__, version="0.30.0")[0],entry)
        del modules['vllm.entrypoints.launchers.cli_args']
        with self.assertRaises(KeyError):api_components(modules.__getitem__, version="0.30.0")


if __name__=='__main__':unittest.main()
