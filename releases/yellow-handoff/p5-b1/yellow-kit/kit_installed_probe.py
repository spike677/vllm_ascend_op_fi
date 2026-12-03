"""Kit-specific installed origin proof; no dependency on a blue install path."""
import hashlib,importlib,os,sys
from pathlib import Path

SITE=Path('/opt/dcat-kit-site')
PREFIXES=('demoncat','fault_injection','dcatpfi_tools','demoncat_fault39','fault39')

def observe(rank):
    for name in ('demoncat.runtime.vllm_ascend.worker_extension.product_host','fault_injection.product_contract','dcatpfi_tools.registry'):
        importlib.import_module(name)
    origins={}
    for name,module in sorted(sys.modules.copy().items()):
        if not any(name==p or name.startswith(p+'.') for p in PREFIXES):continue
        file=getattr(module,'__file__',None)
        if file is None:continue
        path=Path(file).resolve()
        if not path.is_relative_to(SITE):raise ValueError('KIT_INSTALLED_WHEEL_IMPORT_SHADOWED:'+name+':'+str(path))
        origins[name]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if not origins:raise ValueError('KIT_INSTALLED_WHEEL_ORIGINS_EMPTY')
    return dict(rank=rank,pid=os.getpid(),site=str(SITE),origins=origins,status='INSTALLED_WHEEL_IMPORTS_PROVEN')
