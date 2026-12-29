"""Reviewed unchanged C21 writer and ledger identities, never version guesses."""
import hashlib
import inspect
import pathlib
from .foundation_binding import require

PINNED={
    'kv_misdirect':'f6e5ed48c91a47cdafb62e8de0cdfe216371c37fdbf3cb9a32e652b43dc4bca7',
    'storage':'716ec19d4c022b04ec773f33d1d14fa6bfac300d58e7300c4df92c6cfe3a99e7',
    'misdirect_trace':'6eb2b645006b73ac835ee6da93f4ff4645688431747b2659ce12738a5c640066',
}
FUNCTIONS={'kv_misdirect':('call','select_destination'),
    'storage':('SlotLedger.capture','SlotLedger.supersede_by_legal_writer','SlotLedger.consumed','SlotLedger.release'),
    'misdirect_trace':('enabled','prepare','written','legal_writer','skipped','consumed','restored','fail')}


def collect():
    from . import kv_misdirect,storage,misdirect_trace
    sources=[];refs=[]
    for module,names in ((kv_misdirect,('call','select_destination')),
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
