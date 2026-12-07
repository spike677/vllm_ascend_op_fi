"""Observe actual Python stream calls without replacing or replaying them.

Only the calling thread is profiled, and only three reviewed method code objects
produce records. A pre-existing profiler is never replaced. This observer does
not create an event, wait on a stream, or touch a generator.
"""
import contextlib
import inspect
import sys

from .foundation_binding import require


def review_stream_calls(events, producer, consumer):
    """Prove the recorded event was waited on by the actual consumer stream."""
    require(len(events) == 6, 'SAMPLING_STREAM_SEQUENCE_INCOMPLETE')
    expected = [('wait_stream', 'begin'), ('record_event', 'begin'),
        ('record_event', 'end'), ('wait_event', 'begin'),
        ('wait_event', 'end'), ('wait_stream', 'end')]
    require([(e['method'], e['kind'].rsplit('_', 1)[-1]) for e in events] == expected,
        'SAMPLING_STREAM_SEQUENCE_CHANGED')
    require(len({e['frame'] for e in events}) == 1, 'SAMPLING_STREAM_FRAME_CHANGED')
    for first, last in ((0, 5), (1, 2), (3, 4)):
        require(events[first]['call'] == events[last]['call'], 'SAMPLING_STREAM_CALL_JOIN')
    require(events[0]['producer_stream'] == producer and
        all(events[i]['stream'] == consumer for i in (0, 3, 4, 5)) and
        all(events[i]['stream'] == producer for i in (1, 2)), 'SAMPLING_STREAM_DEPENDENCY')
    require(events[2]['event_id'] == events[3]['event_id'], 'SAMPLING_STREAM_EVENT_JOIN')
    return dict(producer_stream=producer, consumer_stream=consumer,
        event_id=events[2]['event_id'], frame=events[0]['frame'])


class StreamCalls:
    def __init__(self, observer, stream_type, identity):
        self.observer = observer
        self.identity = identity
        self.codes = {}
        for name in ('wait_stream', 'record_event', 'wait_event'):
            fn = inspect.getattr_static(stream_type, name)
            require(inspect.isfunction(fn), 'SAMPLING_STREAM_PYTHON_METHOD_REQUIRED:' + name)
            self.codes[fn.__code__] = name
        self.pending = {}
        self.events = {}
        self.callback = self.profile

    def event_id(self, event):
        # Keep event references only until the observed sampler returns. This
        # prevents id reuse; it does not change when the real stream waits.
        key = id(event)
        if key not in self.events:
            self.events[key] = (event, len(self.events) + 1)
        return self.events[key][1]

    def profile(self, frame, event, arg):
        name = self.codes.get(frame.f_code)
        if name is None or event not in ('call', 'return'):
            return
        o = self.observer
        try:
            require(getattr(o.local, 'depth', 0) > 0, 'SAMPLING_STREAM_OUTSIDE_CAPTURE')
            if event == 'call':
                values = frame.f_locals
                row = dict(kind='sampling_stream_begin', frame=o.local.frame,
                    call=o.next_id(), method=name, stream=self.identity(values['self']))
                if name == 'wait_stream':
                    row['producer_stream'] = self.identity(values['stream'])
                if name == 'wait_event':
                    row['event_id'] = self.event_id(values['event'])
                self.pending[id(frame)] = row
                o.append(row)
            else:
                begin = self.pending.pop(id(frame))
                row = dict(kind='sampling_stream_end', frame=o.local.frame,
                    call=begin['call'], method=name, stream=begin['stream'])
                if name == 'record_event':
                    require(arg is not None, 'SAMPLING_STREAM_EVENT_NOT_RETURNED')
                    row['event_id'] = self.event_id(arg)
                o.append(row)
        except Exception as error:
            o.capture_error('SAMPLING_STREAM_OBSERVATION:' + str(error))

    @contextlib.contextmanager
    def scope(self):
        require(sys.getprofile() is None, 'SAMPLING_FOREIGN_PROFILER')
        self.pending.clear()
        self.events.clear()
        sys.setprofile(self.callback)
        try:
            yield
        finally:
            if sys.getprofile() is self.callback:
                sys.setprofile(None)
            else:
                self.observer.capture_error('SAMPLING_PROFILER_OWNER_CHANGED')
            if self.pending:
                self.observer.capture_error('SAMPLING_STREAM_CALL_INCOMPLETE')
            self.pending.clear()
            self.events.clear()
