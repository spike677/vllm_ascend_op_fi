"""One opt-in profiler interval on a dedicated TP2 development instance.

An observation never starts or retries communication. The service uses its
existing process group and implementation. No performance analysis runs on
a Worker. Raw profiler output is for a separate, offline review.
"""
import json
import os
from pathlib import Path
import shutil
import threading
import time


def require(value, code):
    if not value:
        raise ValueError('TP_PROFILE_' + code)


def metadata(group, rank, device):
    """Only inspect an already initialized group. Do not make one for the trace."""
    backend = group._get_backend(device)
    name = backend.get_hccl_comm_name(rank, init_comm=False)
    require(type(name) is str and 0 < len(name) <= 512, 'GROUP')
    stream = backend.get_coll_stream_id(device)
    require(type(stream) is int and stream >= 0, 'STREAM')
    return dict(communication_group=name, collective_stream_id=stream)


def recorder(path, label):
    from torch_npu import profiler
    config = profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1)
    handler = profiler.tensorboard_trace_handler(str(path), worker_name=label, analyse_flag=False)
    return profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                            record_shapes=False, profile_memory=False, with_stack=False,
                            on_trace_ready=handler, experimental_config=config)


class FirstSum:
    """Capture exactly the first eligible SUM in one existing activation."""
    def __init__(self, directory, identity, generation, operation):
        self.directory = directory
        self.rank = identity['rank']
        self.record = dict(rank=self.rank, boot=identity['boot'], pid=os.getpid(),
                           tp=identity['tp'], generation=generation, operation=operation,
                           attempt=0, error=None, stopped=False, returned=False,
                           measurement_only=True, actual_symbol_proven=False)
        self.profiler = None

    def fail(self, where, exc):
        if self.record['error'] is None:
            self.record['error'] = [where, type(exc).__name__, str(exc)[:120]]

    def begin(self, group, tensor):
        if self.record['attempt']:
            return False
        self.record['attempt'] = 1
        try:
            self.record['before'] = metadata(group, self.rank, tensor.device)
            self.record.update(thread=threading.get_native_id(), ptr=tensor.data_ptr(),
                               elements=tensor.numel(), device=str(tensor.device),
                               shape=list(tensor.shape), dtype=str(tensor.dtype))
            prof = recorder(self.directory, self.directory.name)
            self.profiler = prof
            prof.start()
            self.record['begin_ns'] = time.monotonic_ns()
            return True
        except Exception as exc:
            self.fail('begin', exc)
            self.stop()
            return False

    @staticmethod
    def source(host, ptr):
        """Take bounded words and an exact argmax from the existing CPU copy."""
        import struct
        import torch
        require(host.device.type == 'cpu' and host.is_contiguous()
                and host.dtype == torch.bfloat16 and host.numel(), 'ORIGINAL')
        flat = host.view(torch.int16).flatten()
        magnitude = host.float().abs().flatten()
        peak = int(magnitude.argmax())
        n = flat.numel()
        picks = [i * (n - 1) // max(1, min(64, n) - 1) for i in range(min(64, n))]
        return dict(ptr=ptr, positions=picks, words=flat[picks].tolist(),
                    peak_index=peak, peak_word=int(flat[peak]),
                    peak=struct.pack('>f', float(magnitude[peak])).hex())

    def stop(self):
        # A failed stop remains visible and prevents a clean audit.
        if self.profiler is not None:
            try:
                self.profiler.stop()
                self.record['stopped'] = True
                self.profiler = None
            except Exception as exc:
                self.fail('stop', exc)

    def finish(self, group, tensor, returned):
        try:
            self.record['returned'] = returned
            self.record['return_ns'] = time.monotonic_ns()
            if returned:
                import torch
                torch.npu.synchronize(tensor.device)
                self.record['synchronized_ns'] = time.monotonic_ns()
                self.record['after'] = metadata(group, self.rank, tensor.device)
                require(self.record['before'] == self.record['after'], 'DOMAIN_DRIFT')
        except Exception as exc:
            self.fail('finish', exc)
        finally:
            self.stop()


def create(identity, generation, operation):
    """A sealed trial path is required in addition to ordinary activation proof."""
    from .service_dedicated_worker import replay
    profile = json.loads(Path('/trial/profile.json').read_bytes())
    require(profile.get('measurement') == 'tp-profiler' and profile['protocol'] == 'tp-sum'
            and profile['operation'] == 'dedicated-visual'
            and profile['model'] in ('q4', 'v41')
            and replay() == 'tp-sum'
            and not identity['plugin'] and not identity['measure']
            and identity['runtime']['dp'] == 1 and identity['tp'] == [0, 1]
            and type(identity['rank']) is int and identity['rank'] in (0, 1)
            and type(generation) is int and generation > 0 and identity['pid'] == os.getpid(),
            'SCOPE')
    root = Path('/evidence')
    require(root.resolve(strict=True) == root and shutil.disk_usage(root).free >= 10 * 2**30,
            'SPACE')
    label = 'tp-g%d-r%d' % (generation, identity['rank'])
    path = root / label
    path.mkdir(mode=0o700)
    return FirstSum(path, identity, generation, operation)
