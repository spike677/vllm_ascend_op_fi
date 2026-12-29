"""Optional local evidence for an isolated validation service, independent of injection."""
import hashlib
import json
from pathlib import Path


class LogitTap:
    def __init__(self, runner, rank):
        self.calls = self.written = self.dropped = 0
        self.failed = None
        self.root = Path('/evidence') / ('logits-rank-' + str(rank))
        self.root.mkdir(mode=0o700)
        self.valid = None
        sample, logits = runner.sample, runner.model.compute_logits

        def observe_sample(hidden_states, input_batch, *a, **kw):
            self.valid = int(input_batch.logits_indices.shape[0])
            try:
                return sample(hidden_states, input_batch, *a, **kw)
            finally:
                self.valid = None

        def observe_logits(*a, **kw):
            result = logits(*a, **kw)
            if self.valid and result is not None:
                self.calls += 1
                try:
                    self.capture(result)
                except Exception as e:
                    self.failed = self.failed or type(e).__name__
            return result
        runner.sample, runner.model.compute_logits = observe_sample, observe_logits

    def capture(self, tensor):
        import torch
        x = tensor[:self.valid].detach()
        if self.written + x.numel()*x.element_size() > 768*2**20:
            self.dropped += 1
            return
        if x.ndim != 2 or len(x) != self.valid:
            raise ValueError('LOGITS_SHAPE')
        raw = x.cpu().contiguous().view(torch.uint8).numpy().tobytes()
        stem = '%05d' % self.calls
        with (self.root / (stem + '.bin')).open('xb') as stream:
            stream.write(raw)
        info = dict(step=self.calls, dtype=str(x.dtype), shape=list(x.shape),
                    sha256=hashlib.sha256(raw).hexdigest())
        with (self.root / 'index.jsonl').open('a') as f:
            f.write(json.dumps(info)+'\n')
        self.written += len(raw)

    def status(self):
        return dict(calls=self.calls, bytes=self.written, dropped=self.dropped, failed=self.failed)
