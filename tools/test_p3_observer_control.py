import importlib.util
from pathlib import Path
import sys,tempfile,types,unittest
from unittest.mock import patch

class Tests(unittest.TestCase):
    def load(self):
        stub=types.ModuleType('dcatpfi_contract_survey.worker');stub.V11SurveyExtension=object
        p=Path(__file__).resolve().parents[1]/'experiments/v2_readonly_20261209/observer_control_probe.py'
        with patch.dict(sys.modules,{'dcatpfi_contract_survey.worker':stub}):
            spec=importlib.util.spec_from_file_location('recorder_test',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        return m
    def test_one_original_call_and_instance_wrapper_restore(self):
        class Model:
            def compute_logits(self,value):self.calls+=1;return value
        model=Model();model.calls=0;original=Model.compute_logits
        with tempfile.TemporaryDirectory() as root:
            recorder=self.load().Recorder(model,0,root);seen=[];recorder.record=seen.append
            recorder.begin('off');value=object();self.assertIs(model.compute_logits(value),value)
            recorder.label=None
            inner=model.compute_logits
            model.compute_logits=lambda value:inner(value)
            recorder.begin('on');self.assertIs(model.compute_logits(value),value);recorder.label=None
            with self.assertRaisesRegex(ValueError,'OWNERSHIP'):recorder.remove()
            del model.compute_logits;self.assertTrue(recorder.remove()['restored'])
            self.assertIs(Model.compute_logits,original);self.assertEqual(model.calls,2);self.assertEqual(seen,[value,value])
    def test_foreign_instance_binding_rejected(self):
        class Model:
            def compute_logits(self,value):return value
        model=Model();model.compute_logits=lambda x:x
        with self.assertRaisesRegex(ValueError,'FOREIGN_BINDING'):self.load().Recorder(model,0,'unused')
    def test_exception_preserved(self):
        class Model:
            def compute_logits(self,value):raise RuntimeError('original')
        model=Model();r=self.load().Recorder(model,0,'unused')
        try:
            with self.assertRaisesRegex(RuntimeError,'original'):model.compute_logits(1)
        finally:r.remove()

if __name__=='__main__':unittest.main()
