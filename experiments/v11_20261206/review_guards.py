"""Account for frozen guard predicates and imported validation files."""
import ast,collections,hashlib,json,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[2]
BASE='cf6dc0ace9641661fad41982645acf390dadb2ca'


def old(path):return subprocess.check_output(['git','-C',str(ROOT),'show',BASE+':'+path])


def predicates(raw,path):
    tree=ast.parse(raw);out=[]
    for node in ast.walk(tree):
        condition=None
        if isinstance(node,(ast.If,ast.Assert)):condition=node.test
        elif isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='require' and node.args:condition=node.args[0]
        if condition is None:continue
        text=ast.unparse(condition)
        if '_source_sha' in text:continue # Explicit source contract relocation checked separately.
        out.append(dict(path=path,line=node.lineno,condition=text,ast=ast.dump(condition)))
    return out


def main():
    names=subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-r','--name-only',BASE,'fault_injection/b3'],text=True).splitlines()
    files=[];guards=[];all_new=collections.Counter();literal_shas=set();imports=set()
    import re
    for p in sorted((ROOT/'fault_injection/b3').glob('*.py')):
        all_new.update(g['ast'] for g in predicates(p.read_bytes(),str(p.relative_to(ROOT))))
    for name in names:
        if not name.endswith('.py'):continue
        raw=old(name);current=(ROOT/name).read_bytes()
        files.append(dict(path=name,before_sha256=hashlib.sha256(raw).hexdigest(),after_sha256=hashlib.sha256(current).hexdigest(),unchanged=raw==current))
        rows=predicates(raw,name);guards+=rows
        literal_shas.update(re.findall(r"['\"]([0-9a-f]{64})['\"]",raw.decode()))
        for node in ast.walk(ast.parse(raw)):
            if isinstance(node,ast.ImportFrom) and node.module and node.module.startswith(('fault_injection.','demoncat.')):
                p=node.module.replace('.','/')+'.py'
                if node.module.startswith('demoncat.'):p='src/'+p
                imports.add(p)
    missing=[]
    for g in guards:
        if all_new[g['ast']]:all_new[g['ast']]-=1
        else:missing.append({k:v for k,v in g.items() if k!='ast'})
    sys.path.insert(0,str(ROOT));from fault_injection.b3.stack import SOURCES
    source_match=set(SOURCES.values())==literal_shas
    imported=[]
    for p in sorted(imports):
        if not (ROOT/p).is_file():continue
        raw=old(p);current=(ROOT/p).read_bytes()
        imported.append(dict(path=p,sha256=hashlib.sha256(raw).hexdigest(),unchanged=raw==current,
                             static_predicate_count=len(predicates(raw,p))))
    report=dict(status='PASSED' if not missing and source_match and all(x['unchanged'] for x in imported) else 'FAILED',
                base=BASE,source_contracts=len(SOURCES),source_constants_exact=source_match,
                original_static_predicates=len(guards),missing_predicates=missing,files=files,imported_validation_files=imported,
                predicates=[{k:v for k,v in g.items() if k!='ast'} for g in guards],
                note='Static preservation check, not executed-guard coverage or NPU evidence; source comparisons reviewed via explicit contract migration.',
                qualification_granted=False)
    path=ROOT/'docs/v1.1-20261206/guard-preservation.json';path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('files','predicates','imported_validation_files')}))
    raise SystemExit(report['status']!='PASSED')


if __name__=='__main__':main()
