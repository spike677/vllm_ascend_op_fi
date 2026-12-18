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

    def test_only_ordered_dummy_increment_may_differ_after_query(self):
        from tools.service_validation.replica_projection_review import last_read
        def stage(n):
            return [dict(r, replica_axis=dict(r['replica_axis'], dummy=n, engine=i))
                    for i, r in enumerate((self.empty, self.one))]
        prior, pre, final = stage(1), stage(4), stage(6)
        self.assertEqual(last_read(prior, pre, final)[1]['prepared'], 4)
        for bad in ('readers', 'no_forward', 'steps', 'attempts', 'dummy', 'rank', 'missing'):
            after=deepcopy(final)
            if bad=='readers':
                after[1]['readers'] += 1
            elif bad=='no_forward':
                after[1]['replica_axis'][bad] += 1
            elif bad=='steps':
                after[1]['replica_axis']['steps'][0]['counts'].reverse()
            elif bad=='attempts':
                after[1]['attempts']['failed'] = 1
            elif bad=='dummy':
                after[1]['replica_axis'][bad] = 2
            elif bad=='rank':
                after.reverse()
            elif bad=='missing':
                after.pop()
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                last_read(prior, pre, after)
