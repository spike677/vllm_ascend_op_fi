"""Bind reviewed components to live objects, without granting qualification.

The registry selects semantic roles. Existing providers still validate dynamic
arguments, actual consumers and recovery. No observer-derived role fallback.
"""
import hashlib
import inspect
from pathlib import Path
from .component_rules import REGISTRY
from .unreviewed_path import UnreviewedPath


def qualified(cls):
    return cls.__module__ + '.' + cls.__qualname__


class ComponentRegistry:
    def __init__(self, image_digest, *, model=None, registry=REGISTRY):
        self.image_digest = image_digest
        self.rules = registry['images'].get(image_digest)
        self.input_sha256 = dict(registry['input_sha256'])
        self.hashes = {}
        self.model = model
        self.model_checked = False

    def role(self, name):
        if self.rules is None:
            raise UnreviewedPath('M2_SOFTWARE_STACK_ADAPTER_REQUIRED')
        if self.model is not None and not self.model_checked:
            model_name=qualified(type(self.model))
            declaration=self.rules['model_types'].get(model_name)
            if declaration is None:
                raise UnreviewedPath('M2_ARCHITECTURE_WIRING_REQUIRED:'+model_name)
            self.source(type(self.model),expected=declaration['sha256'])
            self.model_checked=True
        value = self.rules['roles'].get(name)
        if value is None:
            raise UnreviewedPath('M2_COMPONENT_ROLE_ADAPTER_REQUIRED:' + name)
        return value

    def component_sites(self, role):
        if role!='decoder.dynamic_quant_projection' or self.model is None:return set()
        if not hasattr(self,'shared_projection_sites'):
            from .shared_prepared_runtime import groups
            plans=groups(self.model,self)
            modules=dict(self.model.named_modules())
            self.shared_projection_sites={id(modules[path]) for plan in plans for path in plan['consumers']}
        return self.shared_projection_sites

    def source(self, obj, *, expected=None):
        try:
            path = inspect.getsourcefile(obj)
            if not path:
                raise ValueError('no Python source')
            if path not in self.hashes:
                self.hashes[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            digest = self.hashes[path]
        except (TypeError, OSError, ValueError) as error:
            raise UnreviewedPath('M2_COMPONENT_SOURCE_UNREADABLE') from error
        sources = self.rules['sources'] if self.rules else {}
        matches = [relative for relative, sha in sources.items()
                   if sha == digest and Path(path).as_posix().endswith('/' + relative)]
        if not matches or (expected is not None and digest != expected):
            raise UnreviewedPath('M2_COMPONENT_IMPLEMENTATION_UNREVIEWED:' + str(path))
        return dict(path=matches[0], sha256=digest)

    def bind(self, role, obj):
        rule = self.role(role)
        name = qualified(type(obj))
        declaration = rule['implementations'].get(name)
        if declaration is None:
            raise UnreviewedPath('M2_COMPONENT_CLASS_ADAPTER_REQUIRED:' + role + ':' + name)
        source = self.source(type(obj), expected=declaration['sha256'])
        callables = {}
        # CustomOp dispatch may select forward_oot on the instance. Inspect
        # each actual selected callable; a reviewed class cannot bless a patch.
        attributes=declaration.get('callable_attributes',('forward','forward_oot','_forward_method'))
        for attr in attributes:
            method = getattr(obj, attr, None)
            if callable(method):
                function = getattr(method, '__func__', method)
                declared = inspect.getattr_static(type(obj), getattr(function, '__name__', ''), None)
                if getattr(method, '__self__', None) is not obj or declared is not function:
                    raise UnreviewedPath('M2_COMPONENT_CALLABLE_BINDING_CHANGED:' + attr)
                callables[attr] = dict(module=getattr(function, '__module__', None),
                    qualname=getattr(function, '__qualname__', None), **self.source(function))
        if not callables:
            raise UnreviewedPath('M2_COMPONENT_CALLABLE_REQUIRED')
        provider = getattr(obj, 'quant_method', None)
        selected = getattr(provider, 'quant_method', provider)
        quant = None
        if role in ('decoder.dynamic_quant_projection', 'decoder.local_column_projection',
                    'decoder.native_residual_projection'):
            if selected is None or type(selected).__name__ != 'AscendW8A8DynamicLinearMethod':
                raise UnreviewedPath('M2_QUANT_REPRESENTATION_ADAPTER_REQUIRED')
            quant = dict(type=qualified(type(selected)), **self.source(type(selected)))
            self.source(getattr(selected, 'apply'))
        return dict(registry='dcat.component-registry.v1', image_digest=self.image_digest,
            role=role, type=name, mro=[qualified(c) for c in type(obj).__mro__],
            implementation=source, callables=callables, quant_method=quant,
            protocols=[p['component'] for p in rule['protocols']],
            binding_phase=rule['binding_phase'], source_review='M1_SOURCE_RULE_BOUND',
            qualification=rule['qualification'], qualification_granted=False)
