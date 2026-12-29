"""Use real CPython local events, isolated tensors and a two-key buffered replay."""
import gc
import inspect
import io
import json
import sys
import unittest
import weakref
from types import SimpleNamespace

import torch

from dcatpfi_tools.service_reload_probe import Probe, SLOT, trace


def source(st_file, weights):
    for item in weights:
        yield item


def buffer(layer, param_name, bound_args, info):
    info.loaded_weights.append((param_name, bound_args))
    num_loaded = bound_args.arguments['loaded_weight'].numel()
    info.counted += num_loaded


def process(layer, info):
    layer.materialize()
    for name, args in info.loaded_weights:
        param = getattr(layer, name)
        args.arguments['param'] = param
        param.weight_loader(*args.args, **args.kwargs)
    info.done = True


def copy(dst, src):
    return dst.copy_(src)


def fixture(fn, lines):
    # Adjust only the source coordinates of the test doubles.
    import ast
    tree = ast.parse(inspect.getsource(fn))
    for line, value in lines.items():
        for node in ast.walk(tree):
            if getattr(node, 'lineno', None) == line:
                node.lineno = value
            if getattr(node, 'end_lineno', None) == line:
                node.end_lineno = value
    ns = {}
    exec(compile(tree, '<reload-fixture>', 'exec'), ns)
    return ns[fn.__name__]


class Merged:
    tp_rank = 1
    tp_size = 2

    def __init__(self):
        self.weight = torch.empty(4, 3, device='meta')

    def materialize(self):
        self.weight = torch.zeros(4, 3)
        self.weight.weight_loader = self.load

    def load(self, param, loaded_weight, loaded_shard_id):
        shard_size = 2
        shard_offset = loaded_shard_id * shard_size
        start_idx = self.tp_rank * shard_size
        self.copy(param.narrow(0, shard_offset, 2), loaded_weight.narrow(0, start_idx, 2))


class ReloadProbeTests(unittest.TestCase):
    def setUp(self):
        self.stream = io.StringIO()
        self.layer = Merged()
        self.info = SimpleNamespace(loaded_weights=[], counted=0, stage_on_cpu=False)
        self.layer.copy = fixture(copy, {1:102, 2:118})
        self.process = fixture(process, {1:389, 2:399, 3:402, 4:407, 5:408, 6:409, 7:411})
        self.buffer = fixture(buffer, {1:174, 2:204, 3:205, 4:206})
        self.codes = {k:f.__code__ for k,f in dict(source=source, copy=self.layer.copy,
                                                  process=self.process, buffer=self.buffer).items()}
        self.n = 0
        self.error_at = None

        def barrier():
            self.n += 1
            if self.n == self.error_at:
                raise RuntimeError('test sync')

        self.probe = Probe(self.stream,barrier,Merged,{id(self.layer):'merged'})

    def feed(self):
        items = [('gate.weight',torch.arange(12.).reshape(4,3)), ('up.weight',torch.ones(4,3))]
        for idx, (_, value) in enumerate(source('/shards/real.input',items)):
            args = inspect.signature(self.layer.load).bind(self.layer.weight,value,idx)
            self.buffer(self.layer,'weight',args,self.info)
        return weakref.ref(items[0][1])

    def rows(self):
        return [json.loads(line) for line in self.stream.getvalue().splitlines()]

    def closed(self):
        self.assertIsNone(sys.monitoring.get_tool(SLOT))
        self.assertFalse(any(sys.monitoring.get_local_events(SLOT,c) for c in self.codes.values()))

    def test_exact_source_two_replays_and_return(self):
        original = self.layer.copy
        with self.probe.record(self.codes):
            tensor = self.feed()
            self.assertEqual(self.n,0)
            self.process(self.layer,self.info)
        self.closed()
        self.assertIs(original,self.layer.copy)
        self.info.loaded_weights.clear()
        gc.collect()
        self.assertIsNone(tensor())
        events = self.rows()
        replays = [e for e in events if e['event']=='replay']
        copies = [e for e in events if e['event']=='copy']
        self.assertEqual([e['origin']['yielded']['key'] for e in replays],['gate.weight','up.weight'])
        self.assertEqual([e['origin']['counted_elements'] for e in replays],[12,12])
        self.assertEqual([e['origin']['yielded']['shard'] for e in replays],['real.input']*2)
        self.assertTrue(all(e['origin']['param']['meta'] and not e['actual_param']['meta'] for e in replays))
        self.assertEqual([e['dst']['offset'] for e in copies],[0,6])
        self.assertEqual([e['src']['offset'] for e in copies],[6,6])
        self.assertEqual([e['shape'] for e in [c['src'] for c in copies]],[[2,3]]*2)
        self.assertEqual([e['slice']['loaded_shard_id'] for e in copies],[0,1])
        self.assertEqual(self.n,5)
        self.assertEqual(self.probe.counts['copies_completed'],2)
        self.assertEqual(events[-1]['event'],'layer_return')

    def test_failed_before_copy_cannot_claim_completion_or_retry(self):
        self.error_at = 2
        with self.assertRaisesRegex(RuntimeError,'test sync'), self.probe.record(self.codes):
            self.feed()
            self.process(self.layer,self.info)
        self.closed()
        self.assertEqual(self.layer.weight.count_nonzero().item(),0)
        self.assertEqual(self.n,2)
        self.assertEqual(self.probe.counts['copies_completed'],0)
        self.assertEqual(self.rows()[-1]['stage'],'before_copy')
        self.assertIsNotNone(self.probe.slot)

    def test_returned_not_synchronized(self):
        self.error_at = 3
        with self.assertRaisesRegex(RuntimeError,'test sync'), self.probe.record(self.codes):
            self.feed()
            self.process(self.layer,self.info)
        self.closed()
        self.assertGreater(self.layer.weight.count_nonzero().item(),0)
        self.assertEqual(self.probe.counts['copies_completed'],0)
        self.assertEqual([e['event'] for e in self.rows()][-2:],['copy_return','sync_begin'])
        self.assertEqual(self.rows()[-1]['stage'],'after_copy')

    def test_busy_slot_not_taken(self):
        sys.monitoring.use_tool_id(SLOT,'owner')
        try:
            with self.assertRaisesRegex(ValueError,'TOOL_IN_USE'),self.probe.record(self.codes):
                raise AssertionError('unexpected call')
            self.assertEqual(sys.monitoring.get_tool(SLOT),'owner')
        finally:
            sys.monitoring.free_tool_id(SLOT)

    def test_reject_outside_dedicated(self):
        identity=dict(rank=1,tp=[0,1],ep=None,measure=False,plugin=False,profile='q4-tp2')
        w=SimpleNamespace(_dcat_service_identity=identity,_dcat_reload_stage=('prepared','op'))
        for overrides in (dict(measure=True),dict(plugin=True),dict(tp=[1,0]),dict(ep=[0,1])):
            w._dcat_service_identity={**identity,**overrides}
            with self.assertRaisesRegex(ValueError,'SCOPE'),trace(w,'op','service'):
                raise AssertionError('not a dry run')
