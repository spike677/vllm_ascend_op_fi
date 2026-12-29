"""Read-only load observation through CPython local monitoring on real tensors."""
import io
import json
from types import SimpleNamespace as NS
import unittest

import torch

from dcatpfi_tools.service_reload_probe import MODE,Probe
from test_reload_probe import Merged,fixture,buffer,copy,source


def process(layer,info):
    layer.materialize()
    for name,args in info.loaded_weights:
        param=getattr(layer,name)
        args.arguments['param']=param
        param.weight_loader(*args.args,**args.kwargs)
    info.post(layer,info)


def post(layer,info):
    quant_method=info.quant
    quant_method.process(layer)
    if info.parameters:
        info.restore(layer,info)


def restore(layer,info):
    for name,param in info.parameters.items():
        param.data.copy_(getattr(layer,name))
    for name,buffer in info.buffers.items():
        buffer.data.copy_(getattr(layer,name))
    info.bound=True


def w4(layer):
    layer.w13_weight=layer.weight.clone()
    layer.w2_weight=layer.scale.clone()
    layer.scale=layer.w2_weight.view(-1)
    layer.weight=layer.w13_weight.view(-1)


class Routed:
    def materialize(self):
        self.weight=torch.tensor([4,5],dtype=torch.int32)
        self.scale=torch.tensor([1.,2.])
        self.extra=torch.tensor([3.,4.])


class Intervals(unittest.TestCase):
    def setUp(self):
        self.process=fixture(process,{1:389,2:399,3:402,4:407,5:408,6:409,7:411})
        self.post=fixture(post,{1:415,2:430,3:446,4:455,5:456})
        self.restore=fixture(restore,{1:474,2:481,3:482,4:483,5:488,6:490})
        self.layer=Routed()
        self.path='language_model.model.layers.0.mlp.experts.routed_experts'
        self.info=NS(loaded_weights=[],parameters={'weight':torch.zeros(2,dtype=torch.int32),
                    'scale':torch.zeros(2)},buffers={'extra':torch.zeros(2)},stage_on_cpu=False,
                    post=self.post,restore=self.restore,quant=NS(process=lambda l:None))
        self.codes=dict(process=self.process.__code__,post=self.post.__code__,restore=self.restore.__code__,
                        source=source.__code__,buffer=buffer.__code__,copy=copy.__code__)
        self.stream=io.StringIO()
        self.n=0
        self.error=None

        def sync():
            self.n+=1
            if self.n==self.error:
                raise RuntimeError('async error')

        self.probe=Probe(self.stream,sync,Merged,{id(self.layer):self.path})

    def run_probe(self):
        self.assertEqual(MODE,'kernel-phases-v2')
        with self.probe.record(self.codes):
            self.process(self.layer,self.info)

    def events(self):
        return [json.loads(line) for line in self.stream.getvalue().splitlines()]

    def test_before_after_metadata(self):
        self.run_probe()
        events=self.events()
        self.assertEqual([i['phase']for i in events[::2]],
                 ['before_materialize','after_materialize','after_replay','before_quant',
                  'after_postprocess']+['before_restore_copy','after_restore_copy']*3+
                 ['before_rebind','layer_complete'])
        self.assertEqual([e['name'] for e in events if 'name' in e],['weight','scale','extra'])
        self.assertEqual([e['src']['dtype']for e in events if 'src'in e],
                         ['torch.int32','torch.float32','torch.float32'])
        self.assertTrue(self.info.bound)
        self.assertTrue(torch.equal(self.info.buffers['extra'],self.layer.extra))

    def test_stop_after_first_copy(self):
        self.error=7
        with self.assertRaisesRegex(RuntimeError,'async error'):
            self.run_probe()
        rows=self.events()
        self.assertEqual(rows[-1]['phase'],'after_restore_copy')
        self.assertEqual(rows[-1]['source_event'],rows[-2]['seq'])
        self.assertEqual(rows[-3]['name'],'weight')
        self.assertTrue(torch.equal(self.info.parameters['weight'],self.layer.weight))
        self.assertEqual(self.info.parameters['scale'].count_nonzero().item(),0)
        self.assertFalse(hasattr(self.info,'bound'))

    def test_nz_boundaries_and_actual_method_return(self):
        method=fixture(w4,{1:315,2:322,3:323,4:324,5:359})
        self.codes['w4']=method.__code__
        self.info.quant.process=method
        self.run_probe()
        phases=[e['phase'] for e in self.events()[::2]]
        self.assertEqual(phases[3:10],['before_quant','before_nz','w13_nz','w2_nz',
                                       'w13_packed','w4_return','after_postprocess'])
        self.assertEqual(self.events()[16]['fields']['w2_weight']['shape'],[2])

    def test_isolate_nz_without_later_copy(self):
        method=fixture(w4,{1:315,2:322,3:323,4:324,5:359})
        self.codes['w4']=method.__code__
        self.info.quant.process=method
        self.error=6
        with self.assertRaisesRegex(RuntimeError,'async error'):
            self.run_probe()
        self.assertEqual(self.events()[-1]['phase'],'w13_nz')
        self.assertFalse(hasattr(self.layer,'w2_weight'))
        self.assertEqual(self.info.parameters['weight'].count_nonzero().item(),0)
