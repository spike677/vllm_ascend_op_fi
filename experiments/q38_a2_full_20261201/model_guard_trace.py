"""Development-only, source-bound line census. Never catches model failures.

The caller opens this scope only around a real model/sampler invocation and
supplies reviewed model-step checks. Control RPCs are deliberately outside it.
It is not enabled by a product FaultConfig or an environment variable.
"""
import hashlib
import json
import os
import sys
import threading
from pathlib import Path


class ModelGuardTrace:
    def __init__(self, root, checks, *, mechanism, owner, rank, step, limit=4096):
        if type(limit) is not int or limit < 1:
            raise ValueError('GUARD_TRACE_INVALID_LIMIT')
        self.identity = dict(mechanism=mechanism, owner=owner, rank=rank, step=step)
        self.root = Path(root).resolve()
        self.limit = limit
        self.targets = {}
        self.hits = {}
        self.truncated = False
        self.thread = None
        self.installed_trace = None
        source_hashes = {}
        for check in checks:
            path = (self.root / check['path']).resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                raise ValueError('GUARD_TRACE_SOURCE_OUTSIDE_ROOT_OR_MISSING')
            if path not in source_hashes:
                source_hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            if source_hashes[path] != check['sha256']:
                raise ValueError('GUARD_TRACE_SOURCE_CHANGED')
            if check.get('scope') != 'model_step':
                raise ValueError('GUARD_TRACE_CONTROL_PATH_EXCLUDED')
            line = check.get('check_line')
            if type(line) is not int or line < 1:
                raise ValueError('GUARD_TRACE_CHECK_LINE_REQUIRED')
            key = (os.path.normcase(str(path)), line)
            if key in self.targets:
                raise ValueError('GUARD_TRACE_DUPLICATE_CHECK')
            self.targets[key] = dict(check)
        self.files = {p for p, _ in self.targets}

    def trace(self, frame, event, arg):
        # Only this worker's model thread is observed; no thread-wide hooks.
        filename = os.path.normcase(frame.f_code.co_filename)
        if filename not in self.files:
            return None
        if event == 'line':
            key = (filename, frame.f_lineno)
            if key in self.targets:
                if key in self.hits:
                    self.hits[key] += 1
                elif len(self.hits) < self.limit:
                    self.hits[key] = 1
                else:
                    self.truncated = True
        return self.trace

    def __enter__(self):
        if sys.gettrace() is not None or self.thread is not None:
            raise ValueError('GUARD_TRACE_EXISTING_TRACER_OR_REENTRY')
        self.thread = threading.get_ident()
        self.installed_trace = self.trace
        sys.settrace(self.installed_trace)
        return self

    def __exit__(self, *error):
        # Never suppress an exception or alter a callable/its return value.
        if self.thread != threading.get_ident():
            raise RuntimeError('GUARD_TRACE_THREAD_CHANGED')
        if sys.gettrace() is not self.installed_trace:
            self.truncated = True
            raise RuntimeError('GUARD_TRACE_REPLACED_BY_OTHER_TRACER')
        sys.settrace(None)
        return False

    def result(self):
        return dict(schema='dcat.model_guard_trace.v1', **self.identity,
                    thread_id=self.thread, truncated=self.truncated,
                    qualification_granted=False,
                    coverage='executed check lines, not proof of every branch or native guard',
                    checks=[dict(self.targets[k], executions=n)
                            for k, n in sorted(self.hits.items())])


class WorkerModelGuardTrace(ModelGuardTrace):
    """Trace only inside explicit Worker model/sampler code entry points.

    A control RPC may arm this object on the same Worker thread. The trace does
    not activate until an entry code is called, so configure/enable/disable are
    excluded. No instance methods or model return values are replaced.
    """
    def __init__(self, *args, entry_codes, context_reader, **kwargs):
        super().__init__(*args, **kwargs)
        if not entry_codes or any(not hasattr(c, 'co_code') for c in entry_codes):
            raise ValueError('GUARD_TRACE_MODEL_ENTRY_CODES_REQUIRED')
        self.entry_codes = frozenset(entry_codes)
        self.context_reader = context_reader
        self.active_frame = None
        self.step_count = 0
        self.first_context = {}
        self.context_counts = {}
        self.observation_errors = []

    def trace(self, frame, event, arg):
        try:
            if event == 'call' and frame.f_code in self.entry_codes and self.active_frame is None:
                self.active_frame = id(frame)
                self.step_count += 1
                self.context = dict(self.context_reader(frame), step=self.step_count)
            if self.active_frame is None:
                return None
            filename = os.path.normcase(frame.f_code.co_filename)
            key = (filename, frame.f_lineno)
            if event == 'line' and key in self.targets and key not in self.first_context:
                if len(self.first_context) < self.limit:
                    self.first_context[key] = dict(self.context)
            if event == 'line' and key in self.targets:
                # Keep each owner/generation separately without storing every
                # step or request. The first/last step and first request list
                # locate the immutable model-step evidence.
                signature = json.dumps(self.context.get('leases', []), sort_keys=True, separators=(',', ':'))
                group = (key, signature)
                if group in self.context_counts:
                    self.context_counts[group]['executions'] += 1
                    self.context_counts[group]['last_step'] = self.step_count
                elif len(self.context_counts) < self.limit:
                    self.context_counts[group] = dict(context=dict(self.context),
                        executions=1, first_step=self.step_count, last_step=self.step_count)
                else:
                    self.truncated = True
            result = super().trace(frame, event, arg)
            if id(frame) == self.active_frame:
                if event == 'return':
                    self.active_frame = None
                return self.trace
            return result
        except Exception as error:
            # Observation failure cannot be mistaken for a mechanism failure.
            # Do not swallow the model exception (trace only inspects events).
            if len(self.observation_errors) < 8:
                self.observation_errors.append(type(error).__name__+':'+str(error))
            self.truncated = True
            self.active_frame = None
            return None

    def result(self):
        result = super().result()
        result.update(model_steps=self.step_count, observation_errors=list(self.observation_errors),
                      coverage='checks executed inside explicit Worker model/sampler entries; first context per check')
        for row in result['checks']:
            key=(os.path.normcase(str((self.root/row['path']).resolve())),row['check_line'])
            row['first_context']=self.first_context.get(key)
            row['owner_contexts']=[value for (where,_),value in self.context_counts.items() if where==key]
        return result
