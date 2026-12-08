"""Experimental full-model prefill + first-decode observer. No product changes."""
import functools
import json
from pathlib import Path
import sys


def prefill_gate(ids, counts, computed, lengths, seen):
    if not ids or any(x is None for x in (counts, computed, lengths)):
        raise RuntimeError('SCHEDULE_METADATA_MISSING')
    if not (len(ids) == len(counts) == len(computed) == len(lengths)):
        raise RuntimeError('SCHEDULE_METADATA_LENGTH')
    fresh = [i for i, n in enumerate(computed) if int(n) == 0]
    if not fresh:
        return False
    if len(fresh) != len(ids) or any(int(n) != int(l) for n, l in zip(counts, lengths)):
        raise RuntimeError('SINGLE_COMPLETE_PREFILL_REQUIRED')
    if any(i in seen for i in ids):
        raise RuntimeError('DUPLICATE_PREFILL')
    return True


def capture_gate(ids, counts, computed, lengths, seen_prefill, seen_decode):
    if prefill_gate(ids, counts, computed, lengths, seen_prefill):
        return 'prefill'
    first = [int(n) == int(l) for n, l in zip(computed, lengths)]
    if not any(first):
        return None
    if not all(first) or any(int(n) != 1 for n in counts):
        raise RuntimeError('SINGLE_COMPLETE_DECODE1_REQUIRED')
    if any(i not in seen_prefill for i in ids):
        raise RuntimeError('DECODE1_WITHOUT_PREFILL')
    if any(i in seen_decode for i in ids):
        raise RuntimeError('DUPLICATE_DECODE1')
    return 'decode1'


class MixStatistics:
    def __init__(self, worker, case):
        sys.path.append('/observerdeps')
        import torch
        self.forward_before = [(m, 'forward' in vars(m), vars(m).get('forward'))
                               for m in worker.model_runner.model.modules()]
        self.alias_globals = [(torch, 'empty', torch.empty), (torch.Tensor, '__mul__', torch.Tensor.__mul__)]
        self.observer_forwards = {}
        self.observer_globals = {}
        from observer_compat import PacketMetadata, isolate_statistics_hooks, preserve_inference_module_forwards
        self.packet_metadata = PacketMetadata(torch)
        from msprobe.pytorch import PrecisionDebugger
        from msprobe.pytorch.dump.api_dump.hook_module import HOOKModule
        from msprobe.pytorch.dump.module_dump import module_processor
        preserve_inference_module_forwards(module_processor)
        isolate_statistics_hooks(HOOKModule)
        self.worker = worker
        self.runner = worker.model_runner
        self.model = self.runner.model
        self.config = dict(task='statistics', level='mix', rank=[], step=[], async_dump=False,
                           dump_path='/evidence/msprobe_rank'+str(worker.rank),
                           statistics=dict(scope=[], list=[], data_mode=['all'], summary_mode='statistics'))
        path = Path('/evidence')/('msprobe_config_rank'+str(worker.rank)+'.json')
        path.write_text(json.dumps(self.config))
        self.debugger = PrecisionDebugger(config_path=str(path))
        self.active = False
        self.enabled = False
        self.stage = None
        self.seen = set()
        self.seen_decode = set()
        self.windows = []
        self.schedules = []
        self.repairs = []
        self.targets = ['full_model_all_layers', 'complete_prefill_and_decode1_only', 'compute_logits']
        self.hook_ids = set()
        self.present = '_prepare_inputs' in vars(self.runner)
        self.saved = vars(self.runner).get('_prepare_inputs')
        original = self.runner._prepare_inputs
        def prepare(scheduler, *args, **kwargs):
            result = original(scheduler, *args, **kwargs)
            if self.enabled:
                b = self.runner.input_batch
                ids = list(b.req_ids)
                counts = [int(scheduler.num_scheduled_tokens[i]) for i in ids]
                computed = [int(b.num_computed_tokens_cpu[i]) for i in range(len(ids))]
                lengths = [int(b.num_prompt_tokens[i]) for i in range(len(ids))]
                row = dict(stage=self.stage, ids=ids, counts=counts, computed=computed, lengths=lengths)
                row['forward_kind'] = capture_gate(ids, counts, computed, lengths, self.seen, self.seen_decode)
                row['capture'] = row['forward_kind'] is not None
                self.schedules.append(row)
                if row['capture']:
                    assert not self.active, 'OBSERVER_WINDOW_OVERLAP'
                    before = {(id(m), attr, k) for m in self.model.modules()
                              for attr in ('_forward_pre_hooks', '_forward_hooks') for k in getattr(m, attr)}
                    self.debugger.start(model=self.model)
                    for m, present, saved in self.forward_before:
                        current = vars(m).get('forward')
                        if current is not saved:
                            self.observer_forwards[id(m)] = current
                    for obj, name, saved in self.alias_globals:
                        self.observer_globals[(id(obj), name)] = getattr(obj, name)
                    # Only msprobe callbacks are isolated. Actual forwards and existing
                    # product consumer hooks retain their TorchDispatchMode context.
                    from torch.utils._python_dispatch import _disable_current_modes
                    for m in self.model.modules():
                        for attr in ('_forward_pre_hooks', '_forward_hooks'):
                            hooks = getattr(m, attr)
                            for k, fn in list(hooks.items()):
                                identity = (id(m), attr, k)
                                if identity in before or identity in self.hook_ids:
                                    continue
                                if 'msprobe' not in getattr(fn, '__module__', ''):
                                    raise RuntimeError('FOREIGN_HOOK_DURING_OBSERVER_START')
                                @functools.wraps(fn)
                                def isolated(*a, _fn=fn, **kw):
                                    with _disable_current_modes():
                                        return _fn(*a, **kw)
                                hooks[k] = isolated
                                self.hook_ids.add(identity)
                    self.repairs.extend(self.packet_metadata.restore_metadata())
                    self.active = True
                    (self.seen if row['forward_kind']=='prefill' else self.seen_decode).update(ids)
                    self.windows.append(dict(row, step=len(self.windows)))
            return result
        self.wrapper = prepare
        self.runner._prepare_inputs = prepare

    def after_execute(self):
        if self.active:
            self.debugger.stop()
            self.debugger.step()
            self.active = False

    def arm(self, stage):
        assert not self.active
        self.stage = stage
        self.seen = set()
        self.seen_decode = set()
        self.enabled = True

    def disarm(self):
        assert not self.active, 'PREFILL_NOT_CLOSED'
        self.enabled = False
        assert self.seen, 'NO_PREFILL_CAPTURED'
        assert self.seen == self.seen_decode, 'DECODE1_CAPTURE_MISSING'
        return dict(windows=self.windows, schedules=self.schedules, targets=self.targets,
                    observer_packet_metadata=sorted(set(self.repairs)))

    def close_research_observer(self):
        """Remove only our observer's wrappers before the unchanged alias guard."""
        assert not self.active and not self.enabled
        assert self.runner._prepare_inputs is self.wrapper, 'OBSERVER_PREPARE_OWNER_CHANGED'
        if self.present:
            self.runner._prepare_inputs = self.saved
        else:
            del self.runner._prepare_inputs
        for m, present, saved in self.forward_before:
            if id(m) not in self.observer_forwards:
                continue
            current = vars(m).get('forward')
            assert current is self.observer_forwards[id(m)], 'OBSERVER_FORWARD_OWNER_CHANGED'
            assert 'msprobe' in getattr(current, '__module__', ''), 'FOREIGN_FORWARD_RESTORE_FORBIDDEN'
            if present:
                m.forward = saved
            else:
                del m.forward
        for m in self.model.modules():
            for attr in ('_forward_pre_hooks', '_forward_hooks'):
                for key in list(getattr(m, attr)):
                    if (id(m), attr, key) in self.hook_ids:
                        del getattr(m, attr)[key]
        for obj, name, saved in self.alias_globals:
            current = getattr(obj, name)
            if current is saved:
                continue
            assert current is self.observer_globals[(id(obj), name)], 'OBSERVER_API_OWNER_CHANGED'
            assert 'msprobe' in getattr(current, '__module__', ''), 'FOREIGN_API_RESTORE_FORBIDDEN'
            setattr(obj, name, saved)
        return dict(alias_boundary_wrappers_restored=True, statistics_forward_hooks_removed=True,
                    remaining_msprobe_global_instrumentation='removed by isolated process exit', alias_guard_unchanged=True)
