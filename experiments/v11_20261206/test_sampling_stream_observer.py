import sys
import copy
import types
import unittest

from fault_injection.b3.sampling_stream_observer import StreamCalls, review_stream_calls


class Stream:
    def __init__(self, number):
        self.number = number
        self.records = self.waits = 0

    def record_event(self, event=None):
        self.records += 1
        return object() if event is None else event

    def wait_event(self, event):
        self.waits += 1

    def wait_stream(self, stream):
        self.wait_event(stream.record_event())


class Observer:
    def __init__(self):
        self.local = types.SimpleNamespace(depth=1, frame=7)
        self.events = []
        self.errors = []
        self.sequence = 0

    def next_id(self):
        self.sequence += 1
        return self.sequence

    def append(self, row):
        self.events.append(row)

    def capture_error(self, error):
        self.errors.append(error)


class SamplingStreamTests(unittest.TestCase):
    def test_actual_calls_once_and_event_join(self):
        o = Observer(); probe = StreamCalls(o, Stream, lambda x: x.number)
        producer, consumer = Stream(1), Stream(2)
        with probe.scope():
            consumer.wait_stream(producer)
        self.assertIsNone(sys.getprofile())
        self.assertEqual((producer.records, consumer.waits), (1, 1))
        self.assertFalse(o.errors)
        self.assertEqual([e['method'] for e in o.events],
            ['wait_stream', 'record_event', 'record_event', 'wait_event', 'wait_event', 'wait_stream'])
        self.assertEqual(o.events[2]['event_id'], o.events[3]['event_id'])
        self.assertEqual(o.events[0]['producer_stream'], 1)
        self.assertEqual(o.events[-1]['stream'], 2)
        self.assertFalse(probe.pending); self.assertFalse(probe.events)
        self.assertEqual(review_stream_calls(o.events, 1, 2)['event_id'], o.events[2]['event_id'])
        for field, value in (('event_id', 99), ('stream', 99), ('frame', 99), ('call', 99)):
            changed = copy.deepcopy(o.events)
            changed[3][field] = value
            with self.assertRaises(ValueError):
                review_stream_calls(changed, 1, 2)
        with self.assertRaises(ValueError):
            review_stream_calls(o.events[:-1], 1, 2)

    def test_foreign_profiler_untouched(self):
        previous = sys.getprofile()
        callback = lambda *args: None
        sys.setprofile(callback)
        try:
            with self.assertRaisesRegex(ValueError, 'SAMPLING_FOREIGN_PROFILER'):
                with StreamCalls(Observer(), Stream, lambda x: x.number).scope():
                    self.fail('must refuse before body')
            self.assertIs(sys.getprofile(), callback)
        finally:
            sys.setprofile(previous)

    def test_failure_removes_own_profiler(self):
        o = Observer()
        with self.assertRaisesRegex(RuntimeError, 'original'):
            with StreamCalls(o, Stream, lambda x: x.number).scope():
                raise RuntimeError('original')
        self.assertIsNone(sys.getprofile())
        self.assertFalse(o.errors)

    def test_observation_error_does_not_change_real_call(self):
        o = Observer(); a, b = Stream(1), Stream(2)
        def invalid(_): raise ValueError('metadata')
        with StreamCalls(o, Stream, invalid).scope():
            b.wait_stream(a)
        self.assertEqual((a.records, b.waits), (1, 1))
        self.assertTrue(o.errors)
        self.assertIsNone(sys.getprofile())
