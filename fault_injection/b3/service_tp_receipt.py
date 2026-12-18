"""A receipt for one existing synchronous torch.distributed SUM, never a second call."""
import inspect
import sys
import threading

import torch.distributed as dist

from .quant_squeeze_v2 import require
from .service_tp_operand import MAX_ELEMENTS
from .service_tp_trace import CallMonitor, sample


class SumReceipt(CallMonitor):
    label = 'demoncat-tp-sum'

    def __init__(self, target):
        self.slot = self.active = self.probe = None
        self.codes = (inspect.unwrap(target).__code__,)
        self.enter, self.leave = self.starting, self.returning

    def starting(self, code, offset):
        self.observe(sys._getframe(1), True, None)

    def returning(self, code, offset, value):
        self.observe(sys._getframe(1), False, value)

    def observe(self, frame, entering, result):
        state = self.active
        if state is None or state['thread'] != threading.get_ident():
            return
        try:
            args = frame.f_locals
            seq = state['events']
            require(frame.f_code is self.codes[0] and len(seq) == (0 if entering else 1)
                    and args['group'] is state['device'] and args['op'] == dist.ReduceOp.SUM
                    and args['async_op'] is False and result is None, 'TP_NOT_SYNC_SUM')
            item = sample(args['tensor'], MAX_ELEMENTS)
            require(item['ptr'] == state['ptr'] and item['shape'] == state['shape']
                    and item['dtype'] == 'torch.bfloat16', 'TP_SEND_ALIAS')
            seq.append(item)
        except Exception as exc:
            # Never divert a peer from its collective if observation fails.
            state.setdefault('error', (type(exc).__name__ + ':' + str(exc))[:128])

    def invoke(self, base, operand, device, *args, **kwargs):
        state = dict(thread=threading.get_ident(), device=device, ptr=operand.data_ptr(),
                     shape=list(operand.shape), events=[])
        recording = self.probe is not None and self.probe.begin(device, operand)
        returned = False
        self.active = state
        try:
            out = base(operand, *args, **kwargs)
            returned = True
        finally:
            self.active = None
            if recording:
                self.probe.finish(device, operand, returned)
        return out, state

    def bound(self):
        return (self.slot is not None and sys.monitoring.get_tool(self.slot) == self.label
                and sys.monitoring.get_local_events(self.slot, self.codes[0]) ==
                    sys.monitoring.events.PY_START | sys.monitoring.events.PY_RETURN)


def verify(state, item, result):
    require('error' not in state and len(state['events']) == 2,
            state.get('error', 'TP_NO_SUM_RECEIPT'))
    send, received = state['events']
    require(send['sha256'] == item.send_sha256 and
            send['ptr'] == received['ptr'] == result.data_ptr()
            and send['stream'] == received['stream'], 'TP_SUM_OPERAND_DRIFT')
    return send, received
