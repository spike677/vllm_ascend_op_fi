"""Local, non-distributed controls for the TP2 diagnostic and its receipt checker."""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import sys

import torch
import torch.distributed as dist
from dcatpfi_tools import service_tp_observer as tp
from dcatpfi_tools.service_discovery import MIDDLEWARE, validate


def local_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
    # Model an in-place result with different values on each rank.
    tensor.fill_(3)


class Communicator:
    def __init__(self, dev):
        self.dev = dev

    def submit(self, x):
        local_reduce(x, group=self.dev)


class Group:
    def __init__(self):
        self.unique_name = 'tp:0'
        self.ranks = [4, 1]
        self.device_group = object()
        self.device_communicator = Communicator(self.device_group)

    def reduce(self, input_):
        self.device_communicator.submit(input_)
        return input_


class Linear:
    def __init__(self, group):
        self.group = group

    def forward(self, x):
        return self.group.reduce(x)


class Project:
    def __init__(self, linear):
        self.linear = linear

    def forward(self, x):
        return self.linear.forward(x)


class Reader:
    def read(self, x):
        return x


class Runner:
    def execute_model(self, scheduler_output, sample, dummy_run=False, is_profile=False):
        output = self.project.forward(sample)
        return self.reader.read(output)


def run(rank=4, bad_sample=False):
    runner, group, reader = Runner(), Group(), Reader()
    linear = Linear(group)
    project = Project(linear)
    runner.project, runner.reader = project, reader
    calls = tp.Calls(runner, False, group, project, linear, reader)
    for name, fn in [('project', project.forward), ('reader', reader.read),
                     ('group', group.reduce), ('dist', local_reduce)]:
        calls.watch(name, fn)
    obj = torch.full((3, 5120), 1 if rank == 4 else 2, dtype=torch.bfloat16)
    if bad_sample:
        obj = obj.unsqueeze(0)
    schedule = NS(num_scheduled_tokens={'x':2,'y':1}, total_num_scheduled_tokens=3)
    calls.start()
    slot = calls.slot
    try:
        runner.execute_model(schedule, obj.clone(), dummy_run=True)
        runner.execute_model(schedule, obj.clone(), is_profile=True)
        result = runner.execute_model(schedule, obj)
        assert not calls.report()['rows']
    finally:
        calls.stop()
    calls.stop()
    assert sys.monitoring.get_tool(slot) is None
    assert obj is result and torch.all(obj == 3)
    return calls.report()


class TpObservation(unittest.TestCase):
    def test_qsa_outer_projection(self):
        linear, inner = object(), NS()
        attention = NS(impl=inner, o_proj=linear)
        layer = NS(self_attn=attention)
        for _ in range(2):
            target, actual = tp.projection_objects(layer, inner, True)
            self.assertIs(target, attention)
            self.assertIs(actual, linear)
            inner.o_proj = object()  # A similarly named inner child is never the writer.
        with self.assertRaisesRegex(ValueError, 'TP_QSA_OWNER'):
            tp.projection_objects(layer, NS(), True)

    def test_v41_projection_and_alias(self):
        linear, inner = object(), NS()
        projector = NS(wo_b=linear)
        attention = NS(v41_impl=inner, wo_b=linear,
                       dsa_attn=NS(dsa_attn=NS(impl=projector)))
        layer = NS(self_attn=attention)
        target, actual = tp.projection_objects(layer, inner, False)
        self.assertIs(target, projector)
        self.assertIs(actual, linear)
        with self.assertRaisesRegex(ValueError, 'TP_DSA_OWNER'):
            tp.projection_objects(layer, NS(), False)
        projector.wo_b = object()
        with self.assertRaisesRegex(ValueError, 'TP_WOB'):
            tp.projection_objects(layer, inner, False)

    def test_scope(self):
        args = NS(tensor_parallel_size=2, data_parallel_size=1, enforce_eager=True,
                  pipeline_parallel_size=1, worker_extension_cls=tp.__name__+'.ObserverWorker',
                  middleware=[MIDDLEWARE])
        opts = dict(DCAT_DISCOVERY_TP=tp.MODE, DCAT_DISCOVERY_DIR='/evidence',
                    DCAT_DISCOVERY_FINAL='before_stop', DCAT_DISCOVERY_SCOPE='image',
                    DCAT_SERVICE_PROFILE='q4-tp2')
        with patch.dict(os.environ, opts, clear=True):
            validate(args)
            for k in ('tensor_parallel_size','data_parallel_size','enforce_eager'):
                with patch.object(args, k, 0):
                    self.assertRaises(ValueError, validate, args)
            with patch.dict(os.environ, {'DCAT_DISCOVERY_EP':'q4-dp2-tp1-ep2'}):
                self.assertRaises(ValueError, validate, args)
            with self.assertRaisesRegex(ValueError, 'OPERATION'):
                tp.ObserverWorker().dcat_service('enable', {})

    def test_events(self):
        report = run()
        self.assertEqual(report['errors'], [])
        self.assertEqual(report['ignored'], 2)
        self.assertTrue(report['finished'])
        self.assertFalse(report['native_proven'] or report['qualification_granted'])
        row, = report['rows']
        self.assertEqual([v for _,v in row['scheduled']], [2,1])
        a,b,c,d = row['events']
        self.assertTrue(a['linear'] and b['communicator'] and b['tp'] and b['synchronous'])
        self.assertEqual(a['value'], b['value'])
        self.assertEqual(c['value'], d['value'])
        self.assertEqual(d['value'], row['read'])
        self.assertNotEqual(b['value']['words'], c['value']['words'])

    def test_bad_observation_does_not_prevent_collective(self):
        report = run(bad_sample=True)
        self.assertEqual(report['rows'], [])
        self.assertIn('TP_SIZE', str(report['errors']))


class PairTests(unittest.TestCase):
    def pair(self):
        reports = []
        for i in (4,1):
            item = run(i)
            item.update(site=dict(rank=i, ranks=[4,1], boot=str(i), name='tp:0',
                                  path='layers.0.self_attn.wo_b', reader='hc_post.x',
                                  communicator='local-fixture', backend='cpu'))
            reports.append(item)
        return reports

    def test_ordered_members_and_different_values(self):
        from collective_observation_review import join
        reports = self.pair()
        parsed = join(reports,[4,1],False)
        self.assertEqual(parsed['counts'],{'tp_bf16_sum':1})
        self.assertEqual(parsed['steps'][0]['different_input_words'],64)
        self.assertFalse(parsed['native_proven'] or parsed['injection_tested'])
        for members in ([1,4],[4],[4,4],[4,0]):
            self.assertRaises(ValueError, join, reports,members,False)
        self.assertRaises(ValueError, join, reports[:1],[4,1],False)

    def test_reject_control_and_bad_witnesses(self):
        from collective_observation_review import join
        for k in ('sum','linear','synchronous','communicator','projection'):
            reports = self.pair()
            reports[1]['rows'][0]['events'][1][k] = False
            self.assertRaises(ValueError, join, reports,[4,1],False)
        for k in ('words','ptr','sha256'):
            reports = self.pair()
            reports[1]['rows'][0]['read'][k] = None
            self.assertRaises(ValueError, join, reports,[4,1],False)
        reports = self.pair()
        for e in reports[1]['rows'][0]['events'][:2]:
            e['value']['words'][0] = 0
        self.assertRaisesRegex(ValueError,'SUM',join,reports,[4,1],False)

    def test_other_routes(self):
        from collective_observation_review import join
        for flag, state, expected in [('tp',False,'other_group'),('kind','dist_scatter','scatter')]:
            pair = self.pair()
            for r in pair:
                r['rows'][0]['events'][1][flag] = state
            self.assertEqual(join(pair,[4,1],False)['counts'],{expected:1})

class LibraryChecks(unittest.TestCase):
    def test_two_real_process_owners(self):
        import copy
        from collective_observation_review import mapping
        order = [4,1]
        paths = ['/one/libhccl.so', '/two/libtorch_npu.so']
        abi = dict(image='q2', torch_npu_files={paths[1]:'b'}, torch_npu='version',
                   libraries={'libhccl.so':dict(path=paths[0],sha256='a')})
        who = [dict(rank=r, pid=r+10, tp=order, ep=None, boot=str(r),
                    versions={'torch-npu':'version'}) for r in order]
        seen = dict(image='q2', wheel='installed', level='S2', tp=order, ep=[],
                    actual_operator_execution=False, qualification_granted=False,
                    libraries={k:dict(path=k,sha256=v) for k,v in zip(paths,'ab')},
                    ranks=[dict(rank=r,pid=r+10,libraries=list(paths)) for r in reversed(order)])
        proof = mapping(seen,abi,who,'installed')
        self.assertFalse(proof['native_call_proven'])
        for field in ('pid','conflicting','missing','sha','rank','moved'):
            x = copy.deepcopy(seen)
            m = x['ranks'][1]
            if field=='pid':
                m['pid'] += 1
            elif field=='conflicting':
                m['libraries'].append('/alt/libhccl.so')
            elif field=='missing':
                m['libraries'].remove(paths[1])
            elif field=='sha':
                x['libraries'][paths[1]]['sha256'] = 'other'
            elif field=='rank':
                m['rank'] = x['ranks'][0]['rank']
            else:
                x['tp'] = list(reversed(order))
            with self.subTest(field=field):
                self.assertRaises(ValueError,mapping,x,abi,who,'installed')
