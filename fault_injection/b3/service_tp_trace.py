"""A scoped CPython call monitor for TP receipts, shared by measurement and binding."""
from hashlib import sha256
import sys


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sample(tensor, limit=8 * 1024 * 1024):
    """A blocking read of the tensor, plus a bounded BF16 sample for a paired CPU sum."""
    import torch
    check(tensor.ndim in (1, 2) and 0 < tensor.numel() <= limit, 'TP_SIZE')
    stream = None
    if tensor.device.type == 'npu':
        stream = int(torch.npu.current_stream(tensor.device).npu_stream)
    host = tensor.detach().to(device='cpu', copy=True).contiguous()
    bits = host.view(torch.uint8).numpy().tobytes()
    pick = []
    if tensor.dtype == torch.bfloat16:
        values = host.view(torch.int16).flatten()
        count = min(64, len(values))
        pick = [int(values[i * (len(values) - 1) // max(count - 1, 1)]) for i in range(count)]
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype=str(tensor.dtype),
                device=str(tensor.device), ptr=tensor.data_ptr(), stream=stream, words=pick,
                sha256=sha256(bits).hexdigest())


class CallMonitor:
    label = 'demoncat-tp-survey'

    def start(self):
        m = getattr(sys, 'monitoring', None)
        check(m is not None and self.slot is None and self.codes, 'TP_MONITOR')
        slot = next((s for s in (3, 4) if m.get_tool(s) is None), None)
        check(slot is not None, 'TP_SLOT')
        m.use_tool_id(slot, self.label)
        self.slot = slot
        try:
            m.register_callback(slot, m.events.PY_START, self.enter)
            m.register_callback(slot, m.events.PY_RETURN, self.leave)
            for code in self.codes:
                m.set_local_events(slot, code, m.events.PY_START | m.events.PY_RETURN)
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if self.slot is None:
            return
        m, slot = sys.monitoring, self.slot
        check(m.get_tool(slot) == self.label, 'TP_LOST_SLOT')
        for code in self.codes:
            m.set_local_events(slot, code, 0)
        for event, own in ((m.events.PY_START, self.enter), (m.events.PY_RETURN, self.leave)):
            old = m.register_callback(slot, event, None)
            if old is not own and old is not None:
                m.register_callback(slot, event, old)
                raise ValueError('TP_CALLBACK_CHANGED')
        check(m.get_events(slot) == 0 and not any(m.get_local_events(slot, c) for c in self.codes),
              'TP_MONITOR_ACTIVE')
        m.free_tool_id(slot)
        self.slot = None
