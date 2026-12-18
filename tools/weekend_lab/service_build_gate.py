"""Release gate for the service distribution. Never execute wheel code during inspection."""
import ast
import configparser
import csv
import hashlib
import io
from importlib.util import resolve_name

from ownership20 import OUT, name

DENY = '保留工具，禁止产品导入'
DEV = {'tools', 'weekend_lab', 'experiments', 'reference_host', 'engineering_closure', 'dcatpfi_field'}
PLUGINS = {
    ('vllm.general_plugins','dcatpfi_service'): 'dcatpfi_tools.service_native:register',
    ('console_scripts','dcat'): 'dcatpfi_tools.service_entry:dcat',
    ('console_scripts','dcatpfi-registry'): 'dcatpfi_tools.service_entry:registry',
    ('console_scripts','dcatpfi-service'): 'dcatpfi_tools.service_entry:host',
}
BOUND = ('dcatpfi_tools.service_native:Middleware', 'fault_injection.b3.service_worker:ServiceExtension',
         'dcatpfi_tools.service_socket:LocalControl', 'dcatpfi_tools.service_discovery:Discovery',
         'dcatpfi_tools.service_discovery:ReadOnlyWorker', 'dcatpfi_tools.service_ep_observer:ObserverWorker',
         'dcatpfi_tools.service_tp_observer:ObserverWorker',
         'dcatpfi_tools.service_replica_checks:NativeReceipts',
         'dcatpfi_tools.service_replica_switch:DedicatedSwitch',
         'dcatpfi_tools.service_dedicated:PairedControl',
         'dcatpfi_tools.service_dedicated_single:SingleDiscovery',
         'dcatpfi_tools.service_dedicated_worker:DedicatedWorker',
         'dcatpfi_tools.service_dedicated_gate:Middleware')


def require(cond, why):
    if not cond:
        raise ValueError(why)


def names(expr):
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return [a+b for a in names(expr.left) for b in names(expr.right)]
    return []


def dependencies(package, tree):
    # Handle imports in lazy branches, aliases, relative references and literal plugin lists.
    calls={'__import__', 'import_module'}
    parents={n:node for node in ast.walk(tree) for n in ast.iter_child_nodes(node)}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ('importlib','builtins'):
            calls.update(a.asname or a.name for a in node.names if a.name in ('__import__','import_module'))
    def absolute(value):
        return resolve_name(value, package) if value.startswith('.') else value
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node,ast.ImportFrom):
            module=absolute('.'*node.level+(node.module or ''))
            yield module
            yield from (module+'.'+a.name for a in node.names)
        elif isinstance(node,ast.Call) and getattr(node.func,'attr',getattr(node.func,'id','')) in calls:
            arg=node.args[0] if node.args else next((x.value for x in node.keywords if x.arg=='name'),None)
            values=names(arg)
            if not values and isinstance(arg,ast.Name):
                parent=parents.get(node)
                while parent is not None:
                    if isinstance(parent,ast.For) and getattr(parent.target,'id',None)==arg.id:
                        if isinstance(parent.iter,(ast.Tuple,ast.List)) and all(names(x) for x in parent.iter.elts):
                            values=[s for x in parent.iter.elts for s in names(x)]
                        break
                    parent=parents.get(parent)
            require(values, 'UNRESOLVED_DYNAMIC_IMPORT:'+package+':'+str(node.lineno))
            yield from (absolute(s) for s in values)


def verify(z, *, inventory=None):
    raw=(OUT/'modules.tsv').read_bytes() if inventory is None else inventory
    records=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')), delimiter='\t'))
    require(records and len({r['path'] for r in records})==len(records),'INVENTORY')
    forbidden={r['path'] for r in records if r['decision']==DENY}
    require(forbidden,'EMPTY_DENY_LIST')
    blocked={name(p) for p in forbidden}
    contaminated={name(r['path']) for r in records if r['dev_reachable']=='Y'}
    paths=z.namelist()
    require(len(paths)==len(set(paths)), 'DUPLICATE_WHEEL_MEMBER')
    modules={name(p):p for p in paths if p.endswith('.py')}
    require(len(modules)==sum(p.endswith('.py') for p in paths),'DUPLICATE_MODULE')
    trees={m:ast.parse(z.read(p),filename=p) for m,p in modules.items()}
    entries=[p for p in paths if p.endswith('.dist-info/entry_points.txt')]
    require(len(entries)==1,'ENTRY_METADATA')
    cfg=configparser.ConfigParser(interpolation=None)
    cfg.optionxform=str
    cfg.read_string(z.read(entries[0]).decode())
    actual={(s,k):v for s in cfg.sections() for k,v in cfg.items(s)}
    require(actual==PLUGINS,'ENTRY_DRIFT')
    for target in (*actual.values(),*BOUND):
        mod,symbol=target.split(':')
        require(mod in trees and any(isinstance(n,(ast.ClassDef,ast.FunctionDef)) and
                n.name==symbol for n in trees[mod].body), 'MISSING_ENTRY:'+target)
    edges={}
    for m,p in modules.items():
        require(not (set(m.split('.')) & DEV or m in blocked),'DEVELOPMENT_PAYLOAD:'+p)
        package=m if p.endswith('/__init__.py') else m.rpartition('.')[0]
        refs=set(dependencies(package,trees[m]))
        edges[m]=set()
        for ref in refs:
            parts=ref.split('.')
            # Include implicitly loaded package initializers in the traversal.
            for k in range(1,len(parts)+1):
                dep='.'.join(parts[:k])
                # A delayed import may never run in the installation smoke test.
                # dependencies() includes both modules and imported symbols. Check
                # only the module at the service package boundary, including
                # "from . import service_x" and literal dynamic imports.
                if ((k == 2 and parts[0]=='dcatpfi_tools') or
                        (k == 3 and parts[:2]==['fault_injection','b3'])) and parts[k-1].startswith('service_'):
                    require(dep in modules, 'MISSING_SERVICE_MODULE:'+m+' -> '+dep)
                if dep in modules or dep in blocked or dep in contaminated or parts[0] in DEV:
                    edges[m].add(dep)
    seen=set()
    todo=[(m,(m,)) for m in sorted(modules)]
    while todo:
        mod,path=todo.pop()
        if mod in seen:
            continue
        require(mod not in blocked and mod.split('.')[0] not in DEV and
                (mod in modules or mod not in contaminated),'DEVELOPMENT_IMPORT:'+' -> '.join(path))
        seen.add(mod)
        todo.extend((child,path+(child,)) for child in sorted(edges.get(mod,())))
    return dict(inventory_sha256=hashlib.sha256(raw).hexdigest(),inventory=len(records),denied=len(forbidden),
                scanned=len(modules),edges=sum(map(len,edges.values())),entrypoints=sorted(actual.values()),
                required_classes=list(BOUND))
