"""Map committed modules, including sparse paths, to actual distribution owners. Never import them."""
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess as sp
import sys
import zipfile
from collections import Counter, defaultdict

from q4_preflight19 import O, D, read, check, sha

ROOT = D.parents[1]
OUT = O/'service20'
ROOTS = ('fault_injection','dcatpfi_tools','src','dcatpfi_field','engineering_closure',
         'native_execution_strategy','profiles','reference_host','tools','experiments')
ORIG = '8e97afd6a7fd422c53cfcc52fa455ad851ebfba1'
BASE = 'd19a4aac96df9e4bf880f94dde19b425b4fc8cb81c8081e9527ad0e5e66f12f8'
GIT = ['git','--work-tree=.','-c','core.bare=false']
START = {
    'dcat':'dcatpfi_tools.b3_cli','CFE/service':'dcatpfi_tools.service_entry', 'registry-legacy':'dcatpfi_tools.registry',
    'registry-b3':'dcatpfi_tools.b3_registry','serving':'dcatpfi_tools.service_api',
    'native-plugin':'dcatpfi_tools.service_native','management':'dcatpfi_tools.service_socket',
    'worker':'fault_injection.b3.service_worker','install-test':'tools.weekend_lab.verify_install20','product-legacy':'dcatpfi_tools.product',
    'host-legacy':'dcatpfi_tools.serving_start','position':'dcatpfi_tools.position_admin',
    'discovery':'dcatpfi_field.__main__', 'field-worker':'dcatpfi_field.worker',
    'legacy-serve':'dcatpfi_tools.b3_serve','validation':'tools.weekend_lab.service_probe20',
    'build':'tools.weekend_lab.build_service20',
    'worker-plugin':'demoncat.runtime.vllm_ascend.worker_extension.deployment_startup',
}
DEV={'tools','experiments','reference_host'}


def name(path):
    return path.removeprefix('src/').removesuffix('.py').replace('/','.').removesuffix('.__init__')


def deps(path, raw):
    base = name(path).split('.')
    if not path.endswith('/__init__.py'):
        base.pop()
    for n in ast.walk(ast.parse(raw)):
        if isinstance(n,ast.Import):
            yield from (a.name for a in n.names)
        if isinstance(n,ast.ImportFrom):
            module = (base[:len(base)+1-n.level] if n.level else [])+([n.module] if n.module else [])
            yield '.'.join(module)
            for a in n.names:
                yield '.'.join(module+[a.name])
        if isinstance(n,ast.Call) and n.args and isinstance(n.args[0],ast.Constant) and (
                getattr(n.func,'attr',None)=='import_module' or getattr(n.func,'id',None)=='__import__'):
            if isinstance(n.args[0].value,str):
                yield n.args[0].value


def sources(ref):
    tree = sp.check_output(GIT+['ls-tree','-rz',ref,'--',*ROOTS], cwd=ROOT)
    files = {}
    for row in tree.split(b'\0'):
        if not row:continue
        meta, path = row.split(b'\t',1)
        path = path.decode()
        if path.endswith(('.py','.sh','.ps1','.cpp','.c','.h','.inc','.toml')) or path.startswith('profiles/'):
            files[path]=meta.split()[-1]
    child=sp.Popen(GIT+['cat-file','--batch'],cwd=ROOT,stdin=sp.PIPE,stdout=sp.PIPE)
    try:
        for path,key in files.items():
            child.stdin.write(key+b'\n')
            child.stdin.flush()
            actual,kind,size=child.stdout.readline().split()
            check(actual==key and kind==b'blob','GIT_BLOB')
            raw=child.stdout.read(int(size))
            check(child.stdout.read(1)==b'\n','BATCH')
            yield path,raw
    finally:
        child.stdin.close()
        check(child.wait()==0,'CAT_FILE')


def wheel(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        check(len(set(z.namelist()))==len(z.namelist()),'WHEEL_DUPLICATE')
        return {s:sha(z.read(s)) for s in z.namelist() if '.dist-info/' not in s}


def table(name, headings, rows):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f, delimiter='\t',lineterminator='\n')
        w.writerow(headings)
        w.writerows(rows)


def build(base, current, ref):
    check(sha(base.read_bytes())==BASE,'BASE_WHEEL')
    old=wheel(base.read_bytes())
    new=wheel(current.read_bytes())
    shipped=defaultdict(list)
    overlays={}
    for model in ('q4','v41'):
        index=read(O/('upgrade19/'+model+'-baseline.json'))
        zpath=O/'field18'/index['name']
        check(sha(zpath.read_bytes())==index['sha256'],'ZIP_DRIFT')
        with zipfile.ZipFile(zpath) as z:
            for p in z.namelist():
                if not p.endswith('.whl'):continue
                files = wheel(z.read(p))
                if 'dcatpfi_b3_candidate' in p:overlays[model]=files
                for s in files:shipped[s].append(model+'/'+Path(p).name.split('-')[0])
    overlaps = sorted(set(old) & (set(overlays['q4']) | set(overlays['v41'])))
    check(len(overlaps)==169 and all(len(set(old)&set(v))==169 for v in overlays.values()),'OVERLAP_SET')
    records=[]
    for p in overlaps:
        hashes=[overlays[m][p] for m in ('q4','v41')]
        owner='demoncatpfi' if p in new else 'legacy-only'
        decision=('拆分到旧环境' if p not in new else
                  '合并相同字节' if set(hashes+[old[p]])=={new[p]} else '替换为主线，复测依赖项')
        records.append([p,owner,decision,*hashes,old[p],new.get(p,'-')])
    table('overlap169.tsv',['module','owner','decision','q4_overlay','v41_overlay','rc8','product'],records)
    raw=dict(sources(ref))
    mods={name(s):s for s in raw if s.endswith('.py')}
    direct,dev,issues=defaultdict(set),defaultdict(set),[]
    for key,path in mods.items():
        try:
            for imp in deps(path,raw[path]):
                if imp.split('.')[0] in DEV:dev[key].add(imp)
                target=imp if imp in mods else key.rpartition('.')[0]+'.'+imp
                if target in mods and target!=key:direct[key].add(target)
        except (SyntaxError,ValueError) as err:
            issues.append([path,str(err)[:120]])
    def closure(roots):
        found=set()
        todo=list(roots)
        while todo:
            key=todo.pop()
            if key in found:continue
            found.add(key)
            todo.extend(direct.get(key,[]))
        return found
    by_entry={n:closure({m}) for n,m in START.items()}
    reverse=defaultdict(set)
    for k,refs in direct.items():
        for other in refs:reverse[other].add(k)
    indirect=set(k for k,v in dev.items() if v)
    todo=list(indirect)
    while todo:
        for x in reverse[todo.pop()]-indirect:
            indirect.add(x)
            todo.append(x)
    # A script entry point, a package initializer and a string-selected Worker
    # are not all discoverable from Python import statements.
    for entry in ('dcat','registry-b3','serving'):
        by_entry[entry].update(closure({'dcatpfi_tools.service_entry'}))
    inventory=[]
    discovery=wheel(next((O/'upgrade19').glob('dcatpfi_field-*.whl')).read_bytes())
    for path in sorted(raw):
        p=path.removeprefix('src/')
        root=path.split('/')[0]
        k=name(path)
        callers=[e for e,m in by_entry.items() if k in m]
        if p in discovery:owner='dcatpfi_field'
        elif p in new:owner='demoncatpfi'
        else:owner='-'
        if owner=='demoncatpfi':
            check(k not in indirect, 'DEVELOPMENT_DEPENDENCY:'+path)
            check(sha(raw[path])==new[p], 'PRODUCT_BYTES:'+path)
        if owner!='-':decision='保留，独立发行'
        elif root in ('experiments','reference_host','profiles'):decision='冻结历史输入'
        elif root=='tools':decision='独立验证或建设工具' if callers else '保留工具，禁止产品导入'
        elif p in shipped or p in old:decision='仅旧环境，按影响迁移'
        else:decision='保留源码，当前不随产品发行'
        inventory.append([path,sha(raw[path]),owner,'Y' if p in old else '-',','.join(shipped.get(p,())) or '-',
                          ','.join(callers) or '-',','.join(sorted(dev[k])) or '-',
                          'Y' if k in indirect else '-',decision])
    table('modules.tsv',['path','source_sha256','owner','rc8','old_kit','entry_static','dev_import','dev_reachable','decision'],inventory)
    return dict(source=ref,rc8_commit=ORIG,rc8_sha=BASE,comparison_sha=sha(current.read_bytes()),
                files=len(inventory),python=len(mods),roots=dict(Counter(r[0].split('/')[0] for r in inventory)),
                owners=dict(Counter(r[2] for r in inventory)),overlap=dict(Counter(r[2] for r in records)),
                direct_development={k:sorted(v) for k,v in dev.items() if v and mods[k] in old},
                unresolved=issues,qualification_granted=False)


if __name__=='__main__':
    output=build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
    (OUT/'ownership.json').write_bytes((json.dumps(output,indent=2,ensure_ascii=False)+'\n').encode())
    print(output['roots'],output['overlap'],len(output['unresolved']))
