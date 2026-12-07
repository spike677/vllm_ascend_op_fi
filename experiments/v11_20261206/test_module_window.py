import unittest
import tempfile
import pathlib
import json
import types
from unittest.mock import patch
import contract_b_module_window as window
from contract_b_module_window import normalized,from_m2,NAMES


class WindowTests(unittest.TestCase):
    def test_registry_receipt_is_read_and_original_output_saved_without_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);folder=root/'item';folder.mkdir()
            (root/'receipt.json').write_text(json.dumps({'exit_code':0,'observed':True}))
            run=types.SimpleNamespace(stdout='JSON_FILE=/evidence/receipt.json\n',stderr='',returncode=0)
            with patch.object(window.w,'ROOT',root),patch.object(window.subprocess,'run',return_value=run) as command:
                result=window.cli(folder,'inject','norm.output_gain')
            self.assertTrue(result['observed'])
            self.assertEqual(json.loads((folder/'inject.json').read_text())['returncode'],0)
            self.assertEqual(command.call_args.args[0][-2:],['enable','norm.output_gain'])

    def test_first_internal_fault_preserves_c22_logits_and_choice_comparison(self):
        old=dict(choices=[dict(index=0,text='actual',finish_reason='length',token_ids=[8])],nonfinite=False,
            hashes=[dict(rank=r,steps=['a'*64]) for r in (0,1)])
        internal=dict(output=dict(choices=old['choices'],nonfinite=False,logits=[
            dict(rank=r,requests=[dict(index=[0],steps=[dict(logits_sha256='a'*64)])]) for r in (0,1)]))
        self.assertEqual(normalized(old),from_m2(internal))
        internal['output']['logits'][1]['requests'][0]['steps'][0]['logits_sha256']='b'*64
        self.assertNotEqual(normalized(old),from_m2(internal))
        self.assertEqual(len(set(NAMES)),13)

    def test_nonfinite_does_not_fabricate_an_answer(self):
        old=dict(choices=[],nonfinite=True,hashes=[dict(rank=r,steps=['c'*64]) for r in (0,1)])
        internal=dict(output=dict(choices=[],nonfinite=True,logits=[dict(rank=r,
            requests=[dict(index=[0],steps=[dict(logits_sha256='c'*64)])]) for r in (0,1)]))
        self.assertEqual(from_m2(internal),normalized(old))
