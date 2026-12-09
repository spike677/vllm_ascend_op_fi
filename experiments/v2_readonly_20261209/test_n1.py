import json
from pathlib import Path
import tempfile
import types
import unittest
import torch
from n1_probe import BoundaryCapture


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__();self.mlp=torch.nn.Linear(3,3)
    def forward(self,x):return self.mlp(x)+1


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.model=torch.nn.Module();self.model.layers=torch.nn.ModuleList([Layer(),Layer()])
    def forward(self,x):
        for layer in self.model.layers:x=layer(x)
        return self.compute_logits(x)
    def compute_logits(self,x):return x*2


class Tests(unittest.TestCase):
    def test_qsa_observer_calls_once_keeps_output_and_removes_binding(self):
        from n1_qsa import QSASelectionCapture
        class Indexer(torch.nn.Module):
            token_topk=8;compress_ratio=4;skip_topk=False
            def __init__(self):super().__init__();self.calls=0
            def _select(self,query,metadata,out):
                self.calls+=1;out.copy_(query.to(torch.int32));return out
        model=Model();layer=model.model.layers[0]
        layer.self_attn=torch.nn.Module();layer.self_attn.indexer=Indexer()
        idx=layer.self_attn.indexer
        metadata=types.SimpleNamespace(num_actual_tokens=2,seq_lens=torch.tensor([2]),query_start_loc=torch.tensor([0,2]))
        query=torch.tensor([[1.,2.],[3.,4.]])
        with tempfile.TemporaryDirectory() as d:
            c=QSASelectionCapture(types.SimpleNamespace(model=model),0,Path(d)/'capture');c.install()
            out=torch.zeros((2,2),dtype=torch.int32);actual=idx._select(query,metadata,out)
            self.assertIs(actual,out);self.assertEqual(idx.calls,1);self.assertTrue(torch.equal(actual,query.to(torch.int32)))
            self.assertTrue(c.remove()['removed']);self.assertNotIn('_select',vars(idx))
            self.assertEqual([e['kind'] for e in c.events],['qsa_input','qsa_output'])
            self.assertEqual(c.events[0]['token_topk'],8)

    def test_capture_keeps_values_rng_and_removes_all_bindings(self):
        model=Model();runner=types.SimpleNamespace(model=model);runner_type=type('Runner',(),{'execute_model':lambda s,x:s.model(x)})
        runner=runner_type();runner.model=model;x=torch.ones(1,3);expected=runner.execute_model(x);rng=torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as d:
            c=BoundaryCapture(runner,0,Path(d)/'capture','model.layers.0');c.install();actual=runner.execute_model(x);r=c.remove()
            self.assertTrue(torch.equal(expected,actual));self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertFalse(r['errors']);self.assertFalse(r['truncated'])
            self.assertNotIn('execute_model',vars(runner));self.assertNotIn('compute_logits',vars(model))
            events=json.loads((Path(d)/'capture/manifest.json').read_text())['events']
            self.assertEqual(len([e for e in events if e['kind']=='module_output']),4)
            self.assertTrue(any(e['kind']=='operator_output' for e in events))
            self.assertTrue(any(e['kind']=='logits_output' for e in events))
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))

    def test_existing_binding_refused(self):
        runner=types.SimpleNamespace(execute_model=lambda:None,model=Model())
        with tempfile.TemporaryDirectory() as d:
            c=BoundaryCapture(runner,0,Path(d)/'capture')
            with self.assertRaisesRegex(ValueError,'N1_EXISTING_BINDING'):c.install()
            self.assertIn('execute_model',vars(runner))

    def test_scalar_bytes_and_budget_are_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            c=BoundaryCapture(None,0,Path(d)/'capture');c.used_files=0
            self.assertEqual(c.tensor_tree(torch.tensor(2.0))[0]['bytes'],4)
            c.used=512*1024**2
            self.assertEqual(c.tensor_tree(torch.tensor(2.0))[0]['omitted'],'CAPTURE_BYTE_BUDGET')
            self.assertTrue(c.truncated)
