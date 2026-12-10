"""Dedicated read-only capture with separate dispatch, API and module channels.

Python wrappers observe dynamic attribute calls only. Cached callables, C++
internals and graph replay remain explicit coverage limits, not inferred hits.
"""
import contextlib
import functools
import hashlib
import inspect
import pathlib
from collections import Counter

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

from .contract_observer import ReadonlyObserver, ObserveMode, _ABSENT


class ThreeChannelObserver(ReadonlyObserver):
    def __init__(self, *args, api_targets=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.api_targets = list(api_targets)
        self.api_inventory = []
        self.channel_counts = Counter()
        self.object_sites = {id(m):p for p,m in self.model.named_modules()}

    def append(self, event):
        kind = event.get('kind', '')
        channel = ('dispatch' if kind == 'operator' else 'module_hook' if kind.startswith('module_')
                   else 'python_api_wrapper' if kind.startswith('api_') else 'control')
        event.setdefault('channel', channel)
        event.setdefault('rank', self.rank)
        calls = getattr(self.local, 'api_calls', [])
        event.setdefault('parent_api_call', calls[-1] if calls else None)
        before = len(self.events)
        super().append(event)
        if len(self.events) > before:
            self.channel_counts[channel] += 1

    def fields(self, value, depth=0):
        """Tensor metadata only, including explicit PreparedLinearInput fields."""
        if depth > 8:
            return {'unobserved': 'NESTING_LIMIT'}
        if isinstance(value, torch.Tensor):
            return self.values(value)
        if type(value) in (tuple, list):
            return [self.fields(v, depth+1) for v in value]
        if type(value) is dict:
            return {str(k): self.fields(v, depth+1) for k,v in value.items()}
        if type(value).__name__ == 'PreparedLinearInput':
            # Dataclass storage only: never execute arbitrary descriptors.
            attrs = vars(value) if hasattr(value, '__dict__') else {}
            return dict(type='PreparedLinearInput', fields={k:self.fields(attrs[k],depth+1)
                for k in ('quantized','scale','output_dtype') if k in attrs},
                missing=[k for k in ('quantized','scale','output_dtype') if k not in attrs])
        if type(value) in (bool, int, float, str) or value is None:
            # No content/prompt collection. Only booleans reveal a predicate.
            return value if type(value) is bool or value is None else {'type':type(value).__name__}
        result={'type':type(value).__module__+'.'+type(value).__qualname__}
        if id(value) in self.object_sites:
            result['module_site']=self.object_sites[id(value)]
            attrs=vars(value)
            result['stored_branch_flags']={k:attrs[k] for k in ('fuse_indexer_projection','use_fused_qsa_prepare')
                                           if type(attrs.get(k)) is bool}
        return result

    def _api_pin(self, obj, attr, site):
        original = getattr(obj, attr, None)
        if not callable(original):
            self.api_inventory.append(dict(site=site,status='UNRESOLVED',reason='CALLABLE_ABSENT'))
            return
        if any(o is obj and n == attr for o,n,_,_ in self.pins):
            return
        old = vars(obj).get(attr, _ABSENT)
        target = getattr(original,'__func__',original)
        try:
            filename = inspect.getsourcefile(target)
            identity = dict(module=getattr(target,'__module__',None),qualname=getattr(target,'__qualname__',None),
                source_sha256=hashlib.sha256(pathlib.Path(filename).read_bytes()).hexdigest() if filename else None)
        except (TypeError,OSError):
            identity = dict(module=getattr(target,'__module__',None),qualname=getattr(target,'__qualname__',None),source_sha256=None)
        self.api_inventory.append(dict(site=site,status='WRAPPED',identity=identity))
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            if not getattr(self.local,'depth',0) or self.truncated:
                return original(*args, **kwargs)
            call = self.next_id()
            if not hasattr(self.local,'api_calls'):
                self.local.api_calls=[]
            def record(kind, **data):
                try:
                    self.append(dict(kind=kind,frame=self.local.frame,site=site,call_id=call,**data))
                except Exception as error:
                    self.capture_error('API_METADATA_UNPROVEN:'+type(error).__name__)
                    self.truncated=True
            try:
                record('api_begin',owner=self.fields(obj),inputs=self.fields(args),kwargs=self.fields(kwargs))
            except Exception as error:
                self.capture_error('API_INPUT_UNPROVEN:'+type(error).__name__)
                self.truncated=True
            self.local.api_calls.append(call)
            # Re-enter only when an opaque dispatcher has popped our mode.
            active = any(isinstance(m,ObserveMode) and m.observer is self for m in _get_current_dispatch_mode_stack())
            mode = contextlib.nullcontext() if active else ObserveMode(self)
            try:
                with mode:
                    result = original(*args, **kwargs)
            except BaseException as error:
                record('api_error',error_type=type(error).__name__)
                raise
            else:
                try:
                    record('api_end',outputs=self.fields(result))
                except Exception as error:
                    self.capture_error('API_OUTPUT_UNPROVEN:'+type(error).__name__)
                    self.truncated=True
                return result
            finally:
                self.local.api_calls.pop()
        setattr(obj,attr,wrapped)
        self.pins.append((obj,attr,old,wrapped))

    def install(self):
        super().install()
        try:
            for obj,attr,site in self.api_targets:
                self._api_pin(obj,attr,site)
        except BaseException:
            self.remove()
            raise

    def page(self,*args,**kwargs):
        result=super().page(*args,**kwargs)
        result.update(channels=dict(self.channel_counts),api_inventory=self.api_inventory,
            coverage_limits=['cached Python references','native interiors without Python calls','graph replay'],
            consumption_proven=False)
        from .environment import fingerprint
        result.pop('sha256',None);result['sha256']=fingerprint(result)
        return result
