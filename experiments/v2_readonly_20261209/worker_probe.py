"""Dedicated readonly V2 logits/identity probe; no fault product dependency."""
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import time
from dcatpfi_contract_survey.worker import V11SurveyExtension
from dcatpfi_contract_survey.readonly_v2_rows import field, request_rows

ABSENT = object()


class LogitsCapture:
    def __init__(self, runner, rank, root):
        self.runner, self.rank, self.root = runner, rank, Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.pins, self.events, self.errors = [], [], []
        self.frame = 0
        self.rows = None

    def pin(self, obj, name, function):
        old = vars(obj).get(name, ABSENT)
        if old is not ABSENT:
            raise ValueError('READONLY_EXISTING_INSTANCE_BINDING:' + name)
        original = getattr(obj, name)
        wrapped = functools.wraps(original)(function(original))
        setattr(obj, name, wrapped)
        self.pins.append((obj, name, old, wrapped))

    def install(self):
        def prepare(original):
            def call(*args, **kwargs):
                result = original(*args, **kwargs)
                self.rows = request_rows(self.runner, result)
                return result
            return call
        def execute(original):
            def call(*args, **kwargs):
                self.frame += 1; self.rows = None
                return original(*args, **kwargs)
            return call
        def sample(original):
            def call(*args, **kwargs):
                self.rows = request_rows(self.runner, field(field(self.runner, 'execute_model_state'), 'input_batch'))
                return original(*args, **kwargs)
            return call
        def logits(original):
            def call(*args, **kwargs):
                result = original(*args, **kwargs)
                try:
                    import torch
                    if not isinstance(result, torch.Tensor) or len(self.events) >= 32:
                        raise ValueError('READONLY_LOGITS_TYPE_OR_CALL_BUDGET')
                    if result.numel() * result.element_size() > 64 * 1024 * 1024:
                        raise ValueError('READONLY_LOGITS_BYTES_BUDGET')
                    raw = result.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                    filename = '%03d.bin' % len(self.events)
                    (self.root/filename).write_bytes(raw)
                    self.events.append(dict(call=len(self.events), frame=self.frame, rank=self.rank,
                        rows=self.rows, shape=list(result.shape), dtype=str(result.dtype), bytes=len(raw),
                        sha256=hashlib.sha256(raw).hexdigest(), file=filename,
                        finite=bool(torch.isfinite(result).all().item())))
                except Exception as error:
                    self.errors.append(repr(error))
                return result
            return call
        try:
            self.pin(self.runner, 'execute_model', execute)
            self.pin(self.runner, 'prepare_inputs', prepare)
            self.pin(self.runner, 'sample_tokens', sample)
            self.pin(self.runner.model, 'compute_logits', logits)
        except BaseException:
            self.remove()
            raise

    def remove(self):
        for obj, name, old, wrapped in reversed(self.pins):
            if vars(obj).get(name) is not wrapped:
                self.errors.append('READONLY_OWNER_CHANGED:' + name)
                continue
            if old is ABSENT:
                delattr(obj, name)
            else:
                setattr(obj, name, old)
        self.pins.clear()
        result = dict(rank=self.rank, events=self.events, errors=self.errors,
                      bytes=sum(e['bytes'] for e in self.events), removed=not self.errors)
        (self.root/'manifest.json').write_text(json.dumps(result, indent=2)+'\n')
        return result


class V2ReadonlyExtension(V11SurveyExtension):
    def v2_readonly(self, action, payload=None):
        if os.environ.get('DCAT_V2_READONLY_AUTHORITY') != 'determinism-and-survey-only':
            raise ValueError('V2_READONLY_AUTHORITY_REQUIRED')
        payload = payload or {}
        if action == 'identity':
            import importlib.metadata as metadata
            cls = type(self.model_runner); source = Path(inspect.getsourcefile(cls))
            cfg = self.model_runner.vllm_config
            return dict(rank=int(self.rank), pid=os.getpid(), ppid=os.getppid(),
                runner=cls.__module__+'.'+cls.__qualname__, source=str(source),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                vllm=metadata.version('vllm'), vllm_ascend=metadata.version('vllm-ascend'),
                eager=cfg.model_config.enforce_eager, prefix_cache=cfg.cache_config.enable_prefix_caching,
                speculative_config=repr(cfg.speculative_config),
                use_v2_model_runner=cls.__module__+'.'+cls.__qualname__ == 'vllm_ascend.worker.v2.model_runner.NPUModelRunner')
        if action == 'logits_start':
            if getattr(self, '_v2_logits', None) is not None:
                raise ValueError('V2_LOGITS_ALREADY_ACTIVE')
            label = payload['label']
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', label):
                raise ValueError('V2_LABEL_INVALID')
            capture = LogitsCapture(self.model_runner, int(self.rank),
                                    Path('/evidence/logits')/label/('rank'+str(self.rank)))
            capture.install(); self._v2_logits = capture
            return dict(rank=self.rank, started=True)
        if action == 'logits_stop':
            capture = getattr(self, '_v2_logits', None)
            if capture is None:
                return dict(rank=self.rank, removed=True, events=[], errors=[], not_installed=True)
            result = capture.remove(); self._v2_logits = None
            return result
        raise ValueError('V2_READONLY_ACTION_UNKNOWN')
