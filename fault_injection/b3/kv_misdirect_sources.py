"""Reviewed C21 writer and M2 slot-ledger dependencies, never version guesses."""
import hashlib
import inspect
import pathlib
from .foundation_binding import require

PINNED={
    'kv_slot_ownership':'a1924eb2b574f4af7deb640c9a52b24d823da482e0b9c058725edc5da4ffed70',
    'kv_misdirect':'8c51a4eb73784013d79d410099f7b467baca58f481eb9ed2ff47f119956e401c',
    'storage':'adf7ab5b6174f24ad3eaa18aa9a2a46c9eaf24738ae7a7133760663aa5fc02c7',
    'kv_slot_access':'f6050eb3254f67fa3952f35ab6bd3b4c82754aafab0215742a6a60007ea0c1de',
    'misdirect_trace':'6eb2b645006b73ac835ee6da93f4ff4645688431747b2659ce12738a5c640066',
}
FUNCTIONS={'kv_slot_ownership':('regions','overlaps','check'),'kv_misdirect':('call','select_destination'),
    'kv_slot_access':('validate','read','write'),
    'storage':('SlotLedger.capture','SlotLedger.supersede_by_legal_writer','SlotLedger.consumed','SlotLedger.release'),
    'misdirect_trace':('enabled','prepare','written','legal_writer','skipped','consumed','restored','fail')}


def collect():
    from . import kv_misdirect,storage,misdirect_trace,kv_slot_access,kv_slot_ownership
    sources=[];refs=[]
    for module,names in ((kv_misdirect,('call','select_destination')),
            (kv_slot_access,('validate','read','write')),
            (kv_slot_ownership,('regions','overlaps','check')),
            (storage.SlotLedger,('capture','supersede_by_legal_writer','consumed','release')),
            (misdirect_trace,('enabled','prepare','written','legal_writer','skipped','consumed','restored','fail'))):
        for name in names:
            fn=getattr(module,name);require(inspect.isfunction(fn),'KV_MISDIRECT_PLAIN_FUNCTION')
            path=inspect.getsourcefile(fn);require(path is not None,'KV_MISDIRECT_SOURCE_REQUIRED')
            key=pathlib.Path(path).stem;digest=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
            expected='SlotLedger.'+name if module is storage.SlotLedger else name
            require(key in PINNED and digest==PINNED[key] and fn.__qualname__==expected
                and fn.__module__=='fault_injection.b3.'+key,'KV_MISDIRECT_SOURCE_UNREVIEWED')
            refs.append((module,name,fn,None));sources.append(dict(name=fn.__qualname__,module=fn.__module__,source_path=path,source_sha256=digest))
    return refs,sources
