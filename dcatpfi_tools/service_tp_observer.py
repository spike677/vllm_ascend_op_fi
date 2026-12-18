"""Blue TP2 diagnostic. Observation only, no substitution or replay of collectives."""
from hashlib import sha256
import inspect
import os
from pathlib import Path
import sys

from .service_discovery import ReadOnlyWorker, check, final_request

MODE = 'tp2-attention-sum'
MAX_STEPS = 24
PARALLEL = 'vllm.distributed.parallel_state'
BASE = 'vllm.distributed.device_communicators.base_device_communicator'
NPU = 'vllm_ascend.distributed.device_communicators.npu_communicator'


def schedule(frame, runner):
    """Keep the actual request boundary. Never count startup, padding or a dummy run."""
    for _ in range(180):
        if frame is None:
            break
        if frame.f_code.co_name == 'execute_model' and frame.f_locals.get('self') is runner:
            local = frame.f_locals
            out = local.get('scheduler_output')
            if out is not None and not (local.get('dummy_run') or local.get('is_profile')):
                counts = out.num_scheduled_tokens
                total = out.total_num_scheduled_tokens
                check(0 < len(counts) <= 8 and all(type(n) is int and n > 0 for n in counts.values())
                      and sum(counts.values()) == total, 'TP_SCHEDULE')
                return [[sha256(str(key).encode()).hexdigest(), n] for key, n in counts.items()]
        frame = frame.f_back
    return None


def sample(tensor):
    """A blocking read of the tensor, plus a bounded BF16 sample for a paired CPU sum."""
    import torch
    check(tensor.ndim in (1, 2) and 0 < tensor.numel() <= 8 * 1024 * 1024, 'TP_SIZE')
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


class Calls:
    """Watch only the selected output projection, then its first residual reader."""
    def __init__(self, runner, q4, group, projection, linear, reader):
        self.runner, self.q4, self.group = runner, q4, group
        self.projection, self.linear, self.reader = projection, linear, reader
        self.slot = None
        self.codes, self.sources, self.rows, self.errors = {}, {}, [], []
        self.enter, self.leave = self.starting, self.returning
        self.live = None
        self.total = self.ignored = 0

    def watch(self, name, fn):
        code = inspect.unwrap(fn).__code__
        path = Path(code.co_filename).resolve(strict=True)
        check(code not in self.codes, 'TP_DUPLICATE_CODE')
        self.codes[code] = name
        self.sources[name] = dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
                                  function=code.co_qualname, line=code.co_firstlineno)

    def select(self):
        import torch.distributed as dist
        from vllm.distributed.parallel_state import GroupCoordinator
        self.watch('project', self.projection.forward if self.q4 else self.projection._forward_o_proj)
        self.watch('reader', self.reader.combine_and_mix if self.q4 else self.reader.hc_post)
        self.watch('group', GroupCoordinator.all_reduce)
        self.watch('scatter', GroupCoordinator.reduce_scatter)
        self.watch('dist', dist.all_reduce)
        self.watch('dist_scatter', dist.reduce_scatter_tensor)
        for name in (BASE, NPU, PARALLEL):
            module = sys.modules[name]
            path = Path(module.__file__).resolve(strict=True)
            self.sources[name] = dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())

    def start(self):
        m = getattr(sys, 'monitoring', None)
        check(m is not None and self.slot is None and self.codes, 'TP_MONITOR')
        slot = next((s for s in (3, 4) if m.get_tool(s) is None), None)
        check(slot is not None, 'TP_SLOT')
        m.use_tool_id(slot, 'demoncat-tp-survey')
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
        check(m.get_tool(slot) == 'demoncat-tp-survey', 'TP_LOST_SLOT')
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
        self.reader = self.projection = self.linear = self.group = self.runner = None

    def starting(self, code, offset):
        try:
            self.observe(sys._getframe(1), code, True, None)
        except Exception as exc:
            self.failed(exc)

    def returning(self, code, offset, result):
        try:
            self.observe(sys._getframe(1), code, False, result)
        except Exception as exc:
            self.failed(exc)

    def failed(self, exc):
        # Do not interrupt the business call or change a peer's collective order.
        if len(self.errors) < 8:
            self.errors.append([self.total, type(exc).__name__, str(exc)[:160]])
        self.live = None

    def observe(self, frame, code, entering, result):
        if self.live is None and self.total >= MAX_STEPS:
            return
        check(frame.f_code is code, 'TP_FRAME')
        name, local = self.codes[code], frame.f_locals
        owner = local.get('self')
        if name == 'project' and owner is self.projection and entering:
            check(self.live is None, 'TP_PENDING')
            rows = schedule(frame, self.runner)
            if rows is None:
                self.ignored += 1
                return
            self.total += 1
            self.live = dict(step=self.total, scheduled=rows, events=[])
            return
        row = self.live
        if row is None:
            return
        if name == 'project' and owner is self.projection and not entering:
            row['output'] = sample(result)
        elif name == 'reader' and owner is self.reader and 'output' in row:
            if entering:
                check('read' not in row, 'TP_MULTIPLE_READERS')
                row['read'] = sample(local['prev_block_output' if self.q4 else 'x'])
            else:
                check('read' in row, 'TP_NO_READER')
                row['reader_returned'] = result is not None
                self.rows.append(row)
                self.live = None
        elif name in ('group', 'scatter', 'dist', 'dist_scatter') and 'output' not in row:
            events = row['events']
            check(len(events) < 16, 'TP_MANY_CALLS')
            event = dict(kind=name, enter=entering)
            events.append(event)
            if name in ('group', 'scatter'):
                event.update(tp=owner is self.group, name=owner.unique_name, ranks=list(owner.ranks),
                             value=sample(local['input_'] if entering else result))
                if entering:
                    event.update(self.lineage(frame))
            else:
                import torch.distributed as dist
                group = local.get('group')
                event.update(tp=group is self.group.device_group, synchronous=local.get('async_op') is False,
                             sum=local.get('op') == dist.ReduceOp.SUM)
                if entering:
                    event.update(self.lineage(frame))
                else:
                    event['none_return'] = result is None
                key = 'tensor' if name == 'dist' else 'input' if entering else 'output'
                if entering or event['synchronous']:
                    event['value'] = sample(local[key])

    def lineage(self, frame):
        # Both the vLLM coordinator and torch.distributed may also serve unrelated groups.
        has_linear = has_device = in_project = False
        path = []
        for _ in range(96):
            frame = frame.f_back
            if frame is None:
                break
            local = frame.f_locals
            obj = local.get('self')
            has_linear |= obj is self.linear or local.get('layer') is self.linear
            has_device |= obj is self.group.device_communicator
            module = frame.f_globals.get('__name__', '')
            if module.startswith(('vllm.', 'vllm_ascend.')):
                path.append([module, frame.f_code.co_qualname, frame.f_lineno])
            if obj is self.projection and self.codes.get(frame.f_code) == 'project':
                in_project = True
                break
        return dict(linear=has_linear, communicator=has_device, projection=in_project, path=path)

    def report(self):
        return dict(schema=1, steps=self.total, ignored=self.ignored, limited=self.total >= MAX_STEPS,
                    pending=self.live is not None, errors=self.errors, sources=self.sources,
                    finished=self.slot is None, rows=self.rows if self.slot is None else [],
                    native_proven=False, qualification_granted=False)


def projection_objects(layer, impl, q4):
    # AscendQSAImpl computes attention. Its owning module runs the gate and
    # then calls o_proj, including on the upstream forward fallback.
    attention = layer.self_attn
    if q4:
        check(attention.impl is impl and attention is not impl, 'TP_QSA_OWNER')
        return attention, attention.o_proj
    check(attention.v41_impl is impl, 'TP_DSA_OWNER')
    projector = attention.dsa_attn.dsa_attn.impl
    check(projector.wo_b is attention.wo_b, 'TP_WOB')
    return projector, attention.wo_b


def select(runner, identity):
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    from fault_injection.b3.service_destination_site import owners
    group = get_tp_group()
    dev = group.device_group
    check(identity['profile'] in ('q4-tp2', 'v41-tp2-ep2') and identity['eager'] and
          len(group.ranks) == group.world_size == 2 and list(group.ranks) == identity['tp'] and
          group.ranks[group.rank_in_group] == identity['rank'] == dist.get_rank() and
          list(dist.get_process_group_ranks(dev)) == identity['tp'] and
          group.device_communicator.device_group is dev, 'TP_GROUP')
    q4 = identity['profile'] == 'q4-tp2'
    path, layer, impl, reader = owners(runner, q4)
    projection, linear = projection_objects(layer, impl, q4)
    site_path = path + ('.self_attn.o_proj' if q4 else '.self_attn.wo_b')
    check(runner.model.get_submodule(site_path) is linear, 'TP_PROJECTION_PATH')
    calls = Calls(runner, q4, group, projection, linear, reader)
    calls.select()
    site = dict(path=site_path,
                reader='combine_and_mix.prev_block_output' if q4 else 'hc_post.x',
                ranks=list(group.ranks), name=group.unique_name, backend=str(dist.get_backend(dev)),
                communicator=type(group.device_communicator).__qualname__,
                rank=identity['rank'], boot=identity['boot'])
    return calls, site


class ObserverWorker:
    """No fault operation is added. Stop collecting before the service shuts down."""
    def dcat_service(self, stage, data):
        check(os.environ.get('DCAT_DISCOVERY_TP') == MODE and
              os.environ.get('DCAT_DISCOVERY_FINAL') == 'before_stop' and
              os.environ.get('DCAT_DISCOVERY_DIR') == '/evidence' and
              'DCAT_DISCOVERY_EP' not in os.environ, 'TP_SCOPE')
        row = ReadOnlyWorker.dcat_service(self, stage, data)
        if not row.get('ok'):
            return row
        if stage == 'identity' and not hasattr(self, '_dcat_tp_calls'):
            calls, self._dcat_tp_site = select(self.model_runner, self._dcat_service_identity)
            calls.start()
            self._dcat_tp_calls = calls
        if stage == 'status':
            calls = self._dcat_tp_calls
            folder = Path('/evidence')
            if (folder/'discovery-startup.json').is_file() and final_request(folder).is_file():
                calls.stop()
            row['tp_observation'] = dict(calls.report(), site=self._dcat_tp_site)
        return row
