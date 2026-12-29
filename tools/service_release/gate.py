"""Validate an offline wheel against its commit, runtime entry points and dependency closure."""
import ast
import configparser
from importlib.util import resolve_name
from pathlib import PurePosixPath

from .inventory import check, inventory, sha, source_path, tsv


COMMANDS={'dcat':'dcatpfi_tools.service_entry:dcat',
          'dcatpfi-registry':'dcatpfi_tools.service_entry:registry'}
WORKER='demoncat.runtime.vllm_ascend.worker_extension'
ALIASES={'dcatpfi_tools.effect_worker:EffectWorker': (WORKER,'DemonCATWorkerExtension'),
         'dcatpfi_tools.service_dedicated_worker:DedicatedWorker': (WORKER,'DemonCATWorkerExtension'),
         'dcatpfi_tools.service_dedicated:Middleware': ('dcatpfi_tools.service_dedicated_gate','Middleware')}
DYNAMIC=(WORKER+':DemonCATWorkerExtension','dcatpfi_tools.service_dedicated:Middleware',
         'fault_injection.b3.service_worker:ServiceExtension',
         'dcatpfi_tools.service_socket:LocalControl','dcatpfi_tools.service_discovery:Discovery',
         'dcatpfi_tools.service_discovery:ReadOnlyWorker','dcatpfi_tools.service_ep_observer:ObserverWorker',
         'dcatpfi_tools.service_tp_observer:ObserverWorker',
         'dcatpfi_tools.service_replica_checks:NativeReceipts',
         'dcatpfi_tools.service_replica_switch:DedicatedSwitch',
         'dcatpfi_tools.service_dedicated:PairedControl',
         'dcatpfi_tools.service_dedicated_single:SingleDiscovery',
         'dcatpfi_tools.service_dedicated_worker:DedicatedWorker',
         'dcatpfi_tools.effect_worker:EffectWorker',
         'dcatpfi_tools.service_dedicated_gate:Middleware')
BUILD_ONLY=('fault_injection.native_build', 'fault_injection.native_adapters',
            'fault_injection.strategy')
DEVELOPMENT={'tools','experiments','reference_host','engineering_closure',
             'dcatpfi_field','tests','native_execution_strategy'}
PACKAGES={'dcatpfi_tools','fault_injection'}


def development(name):
    """Exclude experimental packages, including bare lab imports from isolated scripts."""
    return name in DEVELOPMENT or name.endswith('_lab')


def module(path):
    return path.removeprefix('src/').removesuffix('.py').replace('/','.').removesuffix('.__init__')


def literal(expr):
    if isinstance(expr,ast.Constant) and type(expr.value) is str:
        return expr.value
    if isinstance(expr,ast.BinOp) and isinstance(expr.op,ast.Add):
        a,b=literal(expr.left),literal(expr.right)
        if a is not None and b is not None:
            return a+b
    return None


def references(base,tree):
    """Include deferred branches, relative modules, aliases and literal plugin loops."""
    package=base
    funcs={'__import__','import_module'}
    parents={x:n for n in ast.walk(tree) for x in ast.iter_child_nodes(n)}
    for n in ast.walk(tree):
        if isinstance(n,ast.ImportFrom) and n.module in ('builtins','importlib'):
            funcs.update(a.asname or a.name for a in n.names if a.name in funcs)
    # Follow direct assignments to import functions. Unknown dynamic requests fail closed.
    changed=True
    while changed:
        before=len(funcs)
        for n in ast.walk(tree):
            if isinstance(n,(ast.Assign,ast.AnnAssign)) and getattr(n.value,'id',getattr(n.value,'attr',None)) in funcs:
                for target in (n.targets if isinstance(n,ast.Assign) else [n.target]):
                    if isinstance(target,ast.Name):
                        funcs.add(target.id)
        changed=before!=len(funcs)
    for n in ast.walk(tree):
        if isinstance(n,ast.Import):
            for a in n.names:
                yield a.name,True,False
        elif isinstance(n,ast.ImportFrom):
            name=resolve_name('.'*n.level+(n.module or ''),package)
            yield name,True,False
            for a in n.names:
                if a.name!='*':
                    yield name+'.'+a.name,False,False
        elif isinstance(n,ast.Call) and getattr(n.func,'attr',getattr(n.func,'id',None)) in funcs:
            arg=n.args[0] if n.args else next((a.value for a in n.keywords if a.arg=='name'),None)
            values=[literal(arg)]
            if isinstance(arg,ast.Name):
                parent=parents.get(n)
                while parent is not None:
                    if isinstance(parent,ast.For) and getattr(parent.target,'id',None)==arg.id:
                        if isinstance(parent.iter,(ast.Tuple,ast.List)):
                            values=[literal(item) for item in parent.iter.elts]
                        break
                    parent=parents.get(parent)
            check(values and all(values),'UNRESOLVED_DYNAMIC_IMPORT:'+package+':'+str(n.lineno))
            for value in values:
                if value.startswith('.'):
                    origin=n.args[1] if len(n.args)>1 else next(
                        (x.value for x in n.keywords if x.arg=='package'),None)
                    owner=package if getattr(origin,'id',None)=='__package__' else literal(origin)
                    check(owner,'UNKNOWN_RELATIVE_IMPORT:'+package)
                    value=resolve_name(value,owner)
                yield value,True,True


def closure(graph,root):
    todo=[root]
    seen=set()
    while todo:
        key=todo.pop()
        if key not in seen:
            seen.add(key)
            todo.extend(graph[key])
    return sorted(seen)


def dependencies(paths,trees,rows):
    forbidden={module(r['path']) for r in rows if r['forbidden'] and r['path'].endswith('.py')}
    absent={module(r['path']) for r in rows if r['previous_dev_reachable'] and r['path'].endswith('.py')}-paths.keys()
    dirs={key.rpartition('.')[0] for key in paths}
    namespaces=dirs-paths.keys()
    # In a from-import a member may be an attribute. Resolve actual sibling
    # modules against THIS source revision, including missing wheel members.
    sources={module(r['path']) for r in rows if r['source_sha256'] and r['path'].endswith('.py')}
    blocked=forbidden|absent
    graph={k:set() for k in paths}
    dynamic={}
    for mod,path in paths.items():
        check(not any(mod==key or mod.startswith(key+'.') for key in BUILD_ONLY),'BUILD_ONLY:'+mod)
        check(mod not in blocked and not any(map(development,mod.split('.'))),'DEV_MODULE:'+mod)
        base=mod if path.endswith('/__init__.py') else mod.rpartition('.')[0]
        for name,required,late in references(base,trees[mod]):
            chain=name.split('.')
            if late:
                dynamic.setdefault(mod,set()).add(name)
            for stop in range(1,len(chain)+1):
                target='.'.join(chain[:stop])
                check(target not in blocked and not development(chain[0]),'DEV_IMPORT:'+mod+' -> '+target)
                # This is a shared namespace with historic, separately installed
                # providers. Only the entry package and qwen38 witness ship here.
                # The entry itself and all current backends must be self-contained.
                runtime = mod.startswith((WORKER, 'fault_injection.b3.', 'dcatpfi_tools.effect',
                                          'dcatpfi_tools.service_dedicated'))
                local=(chain[0] in PACKAGES or name==WORKER or name.startswith(WORKER+'.qwen38')
                       or runtime and name.startswith(WORKER+'.'))
                service=(chain[stop-1].startswith('service_') and
                         ((stop==2 and chain[0]=='dcatpfi_tools') or
                          (stop==3 and chain[:2]==['fault_injection','b3'])))
                must_exist=local and stop==len(chain) and (
                    required or name in sources or name.rpartition('.')[0] in namespaces)
                if service or must_exist or target.startswith('fault_injection.b3.bindings.') and required:
                    check(target in paths or target in dirs,'MISSING_RUNTIME:'+mod+' -> '+target)
                if target in paths and target!=mod:
                    graph[mod].add(target)
    return graph,{m:sorted(s) for m,s in sorted(dynamic.items())}


def verify(z,refs,old):
    names=z.namelist()
    check(len(names)==len(set(names)),'DUPLICATE_MEMBER')
    items={}
    paths={}
    trees={}
    for name in names:
        p=PurePosixPath(name)
        check(not p.is_absolute() and '..' not in p.parts and p.as_posix()==name and '\\' not in name,
              'MEMBER_PATH')
        if p.parts[0].endswith('.dist-info'):
            continue
        check(not name.startswith(('fault_injection/native_adapters/', 'fault_injection/native_build/')),
              'RETIRED_NATIVE_MEMBER:'+name)
        path=source_path(name)
        raw=z.read(name)
        check(path in refs and refs[path]==sha(raw),'SOURCE_DRIFT:'+path)
        items[path]=refs[path]
        if p.suffix=='.py':
            key=module(name)
            check(key not in paths,'MODULE_COLLISION:'+name)
            paths[key]=name
            trees[key]=ast.parse(raw,filename=name)
    check(WORKER in paths,'MISSING_RUNTIME:'+WORKER)
    check({name for name in paths if name.startswith(WORKER+'.')} <= {
        WORKER+'.qwen38', WORKER+'.qwen38.physical_storage_witness', WORKER+'.qwen38.lm_head_sources'
    }, 'UNREVIEWED_WORKER_MODULE')
    check('fault_injection/b3/projection_targets.json' in items,'MISSING_TARGET_PLAN')
    # The single-model reader can be invoked by external validation tools,
    # so it need not be reachable from any installed console script.
    manifest='fault_injection/b3/service_model_manifest.py'
    if manifest in refs:
        check(manifest in items,'MISSING_MODEL_MANIFEST')
    if manifest in items or 'fault_injection.b3.service_layer_roles' in trees:
        check('fault_injection/b3/layer_roles.json' in items,'MISSING_LAYER_ROLES')
    # Earlier wheels retain their own interface. If the new preflight
    # is present its independent, non-executable reference is mandatory.
    key='fault_injection.b3.service_v41_stack'
    if key in trees:
        pinned=[literal(n.value) for n in trees[key].body if isinstance(n,ast.Assign)
                and any(getattr(t,'id',None)=='RESOURCE_SHA' for t in n.targets)]
        resource='fault_injection/b3/v41_stack_034.json'
        check(resource in items and pinned==[items[resource]],'V41_SOURCE_BASELINE')
    rows=inventory(refs,old,items)
    graph,dynamic=dependencies(paths,trees,rows)
    entries=[k for k in names if k.endswith('.dist-info/entry_points.txt')]
    check(len(entries)==1,'ENTRY_FILE')
    cfg=configparser.ConfigParser(interpolation=None)
    cfg.optionxform=str
    cfg.read_string(z.read(entries[0]).decode())
    check(cfg.sections()==['console_scripts'] and dict(cfg.items('console_scripts'))==COMMANDS,'ENTRY_SET')
    ends={}
    for ref in (*COMMANDS.values(),*DYNAMIC):
        target,symbol=ref.split(':')
        check(target in trees,'MISSING_ENTRY:'+ref)
        if ref in ALIASES:
            origin,original=ALIASES[ref]
            check(sum(isinstance(n,ast.ImportFrom) and resolve_name('.'*n.level+(n.module or ''),
                  target.rpartition('.')[0])==origin and any(a.name==original and (a.asname or a.name)==symbol
                  for a in n.names) for n in trees[target].body)==1,'MISSING_ALIAS:'+ref)
        else:
            check(sum(isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==symbol
                  for n in trees[target].body)==1,'MISSING_ENTRY:'+ref)
        ends[ref]=closure(graph,target)
    entry=next(n for n in trees[WORKER].body if isinstance(n,ast.ClassDef) and n.name=='DemonCATWorkerExtension')
    methods={'dcat_effect','dcat_service','dcat_visual_step','dcat_resident_readback','dcat_reload_evidence'}
    check({n.name for n in entry.body if isinstance(n,ast.FunctionDef)}==methods,'WORKER_RPC_SET')
    for name in methods:
        origin='dcatpfi_tools.'+('effect_worker' if name=='dcat_effect' else 'service_dedicated_worker')
        check(any(isinstance(n,ast.FunctionDef) and n.name==name for n in trees[origin].body)
              and origin in graph[WORKER],'MISSING_WORKER_METHOD:'+name)
    return rows,dict(inventory=len(rows),inventory_sha256=sha(tsv(rows)),denied=sum(r['forbidden'] for r in rows),
        scanned=len(paths),verified_files=len(items),entrypoints=sorted(COMMANDS.values()),
        required_classes=list(DYNAMIC),edges=sum(len(edges) for edges in graph.values()),
        reachable=ends,dynamic=dynamic,qualification_granted=False)
