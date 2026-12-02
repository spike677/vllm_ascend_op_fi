"""Development-only, source-bound line census. Never catches model failures.

The caller opens this scope only around a real model/sampler invocation and
supplies reviewed model-step checks. Control RPCs are deliberately outside it.
It is not enabled by a product FaultConfig or an environment variable.
"""
import hashlib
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
        for check in checks:
            path = (self.root / check['path']).resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                raise ValueError('GUARD_TRACE_SOURCE_OUTSIDE_ROOT_OR_MISSING')
            if hashlib.sha256(path.read_bytes()).hexdigest() != check['sha256']:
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
        sys.settrace(self.trace)
        return self

    def __exit__(self, *error):
        # Never suppress an exception or alter a callable/its return value.
        if self.thread != threading.get_ident():
            raise RuntimeError('GUARD_TRACE_THREAD_CHANGED')
        sys.settrace(None)
        return False

    def result(self):
        return dict(schema='dcat.model_guard_trace.v1', **self.identity,
                    thread_id=self.thread, truncated=self.truncated,
                    qualification_granted=False,
                    coverage='executed check lines, not proof of every branch or native guard',
                    checks=[dict(self.targets[k], executions=n)
                            for k, n in sorted(self.hits.items())])
