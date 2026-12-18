"""DP-local QSA read accounting. Exercise the installed adapter using CPU operators."""
import json
from copy import deepcopy
from types import SimpleNamespace
import unittest

import test_qsa_replicas as lab
from tools.service_validation.replica_projection_review import check_axis, check_routing
from tools.service_validation.qsa_producer_review import production, classify_reads


class Replay(unittest.TestCase):
    def setUp(self):
        t = lab.Replicas()
        t.setUp()
        self.addCleanup(t.doCleanups)
        rig, inv = t.make(1)
        name = next(n for n in lab.replica.TRANSIENT if 'batch' in n)
        binding = lab.replica.ProducerBinding(rig.runner, inv.targets[name], rig.ops)
        stamp = dict(service='q', owner='tester', generation=1, action='enable')
        binding.step('drained', stamp, name)
        binding.step('applied', stamp, name)
        try:
            self.empty = json.loads(json.dumps(binding.snapshot()))
            request = SimpleNamespace(length=4, num_scheduled_tokens={'first':3, 'second':1},
                                      total_num_scheduled_tokens=4)
            rig.runner.execute_model(request)
            self.one = json.loads(json.dumps(binding.snapshot()))
            rig.runner.execute_model(request)
            self.two = json.loads(json.dumps(binding.snapshot()))
        finally:
            stamp['action'] = 'disable'
            binding.step('drained', stamp, name)
            binding.step('applied', stamp, name)
        self.paths = set(self.one['physical_reads'])

    def test_distinct_batches(self):
        ids, summary = check_axis(self.one, 1, self.paths, True, {})
        check_routing([set(), ids], 2)
        for peer, count in ((ids, 2), (set(), 3), (ids, 4)):
            with self.assertRaisesRegex(ValueError, 'DP_QUERY_TRAFFIC'):
                check_routing([peer, ids], count)
        self.assertEqual(summary['multi'], 1)
        keys, summary = check_axis(self.two, 1, self.paths, True, self.one['replica_axis'])
        self.assertEqual(keys, ids)
        self.assertEqual(summary['valid'], 8)
        self.assertEqual(summary['multi'], 2)
        classify_reads(self.two, self.paths, True, self.one['reader_routes'])
        self.assertEqual(production(self.two, self.paths, True)['reads'], 40)
        with self.assertRaisesRegex(ValueError, 'SEQUENCE'):
            check_axis(self.one, 1, self.paths, True, self.two['replica_axis'])

    def test_phantom_calls_and_corruptions(self):
        self.assertEqual(check_axis(self.empty, 1, self.paths, True, {})[0], set())
        with self.assertRaisesRegex(ValueError, 'IDLE_WRITE'):
            check_axis(dict(self.empty, readers=1), 1, self.paths, True, {})
        for field in ('engine', 'omitted', 'counts', 'requests', 'slots', 'shared_fields',
                      'union', 'reads', 'members'):
            case = deepcopy(self.one)
            axis = case['replica_axis']
            step = axis['steps'][0]
            path = next(iter(self.paths))
            if field in ('engine', 'omitted'):
                axis[field] += 1
            elif field in ('requests', 'slots'):
                step[field][0] = step[field][1]
            elif field == 'counts':
                step['counts'][0] = 0
            elif field == 'reads':
                case['valid_rows'][path] += 1
            elif field == 'members':
                case['producer_members'] = {'1':10}
            elif field == 'union':
                step['shared_fields'][path] = [0,0,0] if case['changed_rows'][path] else [0,1,0]
            else:
                step['shared_fields'][path] = [1,2,2]
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_axis(case, 1, self.paths, True, {})
