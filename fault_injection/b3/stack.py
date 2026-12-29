"""Read-only stack contracts. Observations never grant qualification.

Known hashes are review inputs, never learned from the machine being checked.
Dynamic tensor/schema/ownership guards remain at their original consumers.
"""
import hashlib
import inspect
from pathlib import Path
import types


SOURCES = {
    'attention.backend': '4ba903ee8afb23012e78870034b1280039ccf81edb41b8e16f00e6e5bbc4c076',
    'rope.attention': 'cf7ec7aae45bc83c5a08020210c22b698e8f8cd2629179a85ac7d3e1d1419127',
    'rope.kernel': 'ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d',
    'quant.dynamic': 'ac9bd6ec05356b639665ec05ae21b19e1d0f0dc6723f7568b2f0ab70821285de',
    'native.decoder': 'b642c10eb68978ca0df25f92ea866add08b31e654d99e78eaac0195d8bc6c74b',
    'native.norm': 'b173bf93aa86da125c02b8e2e3b3711ae8128742b7b0a4ffb2a7232433ed6755',
    'sampling.exponential': '59c614b5a2264c3762bb32529e0da5a4c40fab045ad2680dfb7e7be114c0e38d',
    'gdn.device': '9b78eaa5232b6aba526d1ab23e04955b4b932e1cef4ef8d392891b00badec827',
    'gdn.kernel': '5587bf3440e64eda125899f5de2d1ab609061e2b5336f847af101ada51d81058',
    'tp.parallel_state': 'ecfa5eeda697e9982591c93eca835fcc53463267c1c22110700819efcecee74f',
    'tp.communicator': 'c4fafc71bbb3a7652ecdf425bf116e3a9ad203ba44baf005cbab5db88a8b8221',
}
SOURCE_BASE = 'cf6dc0ace9641661fad41982645acf390dadb2ca'
ADDITIONAL_SOURCES = {
    'mla.backend': '67b4479cca16fd164b33b91b2fa4f48e95f2474720e484abdf3b3897a8ea1545',
    'mla.rotary': '7f041448559229932b804872dbb9d77a8a83c5c206e5aa52e30b58daf5cf4d38',
    'mla.model': 'f22d4458a604875fbc3fb194119519734b3f2b2460276ef2091419ed6988f1be',
}


def sha256_file(path):
    if not path or not Path(path).is_file():
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(key, expected, actual, *, kind):
    # None is unknown, not a wildcard; malformed observations cannot pass.
    status = 'UNKNOWN' if expected is None or actual is None else 'MATCH' if type(expected) is type(actual) and expected == actual else 'DRIFT'
    return dict(key=key, kind=kind, expected=expected, actual=actual, status=status,
                qualified=False, reason='REVIEW_REQUIRED' if status != 'MATCH' else None)


class StackAdapter:
    def __init__(self, source_reader=sha256_file):
        self.source_reader = source_reader
        self.observations = {}
        self.current_recipe = None
        self.recipe_observations = {}
        self.probe_cache = {}

    def check_source(self, key, path):
        expected = SOURCES.get(key, ADDITIONAL_SOURCES.get(key))
        actual = self.source_reader(path) if path else None
        value = compare(key, expected, actual, kind='source_sha256')
        if actual is not None and actual != expected:
            from .source_contracts import check_source_contract
            from .reviewed_source_contracts import CONTRACTS
            from .reviewed_source_contracts_030 import CONTRACTS as CONTRACTS_030
            from .reviewed_source_contracts_qwen4 import CONTRACTS as CONTRACTS_QWEN4
            cache_key = (key, str(path), actual)
            if cache_key not in self.probe_cache:
                self.probe_cache[cache_key] = check_source_contract(path, CONTRACTS.get(key, [])+CONTRACTS_030.get(key, [])+CONTRACTS_QWEN4.get(key, []))
            probe = self.probe_cache[cache_key]
            value['source_probe'] = probe
            # Preserve DRIFT as an identity observation, independently of the
            # reviewed structural probe. No new file SHA is learned or trusted.
            value['admissible'] = probe['admissible'] and probe.get('actual_sha256') == actual
        else:
            value['admissible'] = value['status'] == 'MATCH'
        value.update(path=str(path) if path else None, review_base=SOURCE_BASE if key in SOURCES else 'v2-actual-source-review.json')
        self.observations[(key, str(path))] = value
        if self.current_recipe is not None:
            rows = self.recipe_observations.setdefault(self.current_recipe, [])
            if not any((r['key'],r['path'],r['actual']) == (value['key'],value['path'],value['actual']) for r in rows):
                rows.append(dict(value))
        return dict(value)

    def check(self, key, expected, actual, *, kind):
        if kind not in ('schema', 'abi', 'dtype', 'layout', 'binding', 'group'):
            raise ValueError('V11_STACK_CONTRACT_KIND')
        value = compare(key, expected, actual, kind=kind)
        self.observations[(key, kind)] = value
        return dict(value)

    def report(self):
        rows = [dict(v) for _, v in sorted(self.observations.items())]
        return dict(schema='dcat.stack-observations.v1', review_base=SOURCE_BASE,
                    checks=rows, complete=bool(rows) and all(r['status']=='MATCH' for r in rows),
                    qualified=False, scope='observed checks only; runtime consumers retain dynamic guards')


def source_matches(runtime, key, path):
    adapter = getattr(runtime, 'stack_adapter', None)
    if adapter is None:
        adapter = StackAdapter(runtime._source_sha)
    observation = adapter.check_source(key, path)
    if not observation['admissible']:
        from .daily_policy import source_warning
        if source_warning(runtime, key, observation):return True
    return observation['admissible']


def class_name(obj):
    cls = type(obj)
    return cls.__module__+'.'+cls.__qualname__


def binding_observation(obj, name):
    """Inspect descriptors without calling arbitrary getters or proxy methods."""
    missing = object()
    value = inspect.getattr_static(obj, name, missing)
    declared = inspect.getattr_static(type(obj), name, missing)
    ordinary = isinstance(value, types.MethodType)
    instance = ordinary and value.__self__ is obj and value.__func__ is declared
    try:
        instance_attributes = object.__getattribute__(obj, '__dict__')
    except AttributeError:
        instance_attributes = {}
    class_function = (isinstance(value, types.FunctionType) and value is declared
                      and name not in instance_attributes)
    function = value.__func__ if ordinary else value if isinstance(value, types.FunctionType) else None
    source = inspect.getsourcefile(function) if function is not None else None
    chain=[];seen=set();current=function
    while isinstance(current, types.FunctionType) and id(current) not in seen and len(chain)<16:
        seen.add(id(current));chain.append(dict(module=current.__module__,qualname=current.__qualname__))
        current=inspect.getattr_static(current,'__wrapped__',None)
    inner=[]
    for key in ('runnable','model','_inner','__wrapped__'):
        item=inspect.getattr_static(obj,key,missing)
        if item is not missing and not isinstance(item, property) and item is not obj:
            inner.append(dict(attribute=key,type=class_name(item)))
    return dict(name=name,object_type=class_name(obj),mro=[c.__module__+'.'+c.__qualname__ for c in type(obj).__mro__],
                descriptor_type=None if value is missing else class_name(value),
                source_path=source,source_sha256=sha256_file(source),
                package=None if function is None else function.__module__.split('.')[0],
                module=None if function is None else function.__module__,
                qualname=None if function is None else function.__qualname__,wrapped_chain=chain,
                instance_bound_to_self=ordinary and value.__self__ is obj,
                function_matches_class=instance or class_function,
                admissible=instance or class_function,inner_references=inner,
                reason=None if instance or class_function else 'UNKNOWN_OR_WRAPPED_BINDING')
