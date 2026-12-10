"""Byte-level candidate comparison, retaining individual files and receipts."""
import ast, difflib, hashlib, json, pathlib, sys, tarfile

ROOT=pathlib.Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main(revision, worktree):
    w=pathlib.Path(worktree);d=w/'docs/v1.1-20261206/entry-audit-20261207'
    p=ROOT/'.codex-tmp/contracts-candidates'/revision
    old=ROOT/'.codex-tmp/contracts-candidates/daily-r1-20261209'
    identity=json.loads((p/'prepare.json').read_bytes())
    assert sha(p/'input.tar.gz')==identity['archive_sha256']
    if not (p/'source').exists():
        with tarfile.open(p/'input.tar.gz') as t:
            t.extractall(p,members=[m for m in t.getmembers() if m.name.startswith('source/')],filter='data')
    before=json.loads((old/'source-manifest.json').read_bytes());after=json.loads((p/'source-manifest.json').read_bytes())
    previous=json.loads((d/'p3-components-r2-byte-comparison-20261210.json').read_bytes())
    descriptions={r['path']:r['changes'] for r in previous['rows']}
    rows=[]
    for name in sorted(set(before)|set(after)):
        a,b=before.get(name),after.get(name)
        if b:assert sha(p/'source'/name)==b and sha(w/name)==b,name
        status='UNCHANGED' if a==b else 'ADDED' if a is None else 'REMOVED' if b is None else 'CHANGED'
        row=dict(path=name,old_sha256=a,new_sha256=b,status=status,
                 scope='product' if name.startswith(('fault_injection/','dcatpfi_tools/','src/')) else 'test_or_tool',
                 changes=descriptions.get(name,[]))
        if a!=b:
            left=(old/'source'/name).read_text(encoding='utf-8').splitlines() if a else []
            right=(p/'source'/name).read_text(encoding='utf-8').splitlines() if b else []
            diff=list(difflib.ndiff(left,right));row.update(added_lines=sum(s.startswith('+ ') for s in diff),removed_lines=sum(s.startswith('- ') for s in diff))
        rows.append(row)
    sys.path.insert(0,str(p/'source'))
    from fault_injection.b3.module_contracts import RULES
    from fault_injection.b3.contract_dataflow import SchemaRule
    tree=ast.parse((old/'source/fault_injection/b3/module_contracts.py').read_text(encoding='utf-8'))
    rule=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='RULES' for t in n.targets))
    oldrules=eval(compile(ast.Expression(rule),'<old-rules>','eval'),{'SchemaRule':SchemaRule})
    assert [(r.schema,r.kind,r.inputs) for r in oldrules]==[(r.schema,r.kind,r.inputs) for r in RULES]
    strict=previous['strict_files_unchanged']
    assert all(before[n]==after[n] for n in strict)
    cpu=json.loads((p/'cpu.json').read_bytes());installed=[]
    for profile in ('026','qwen4'):
        f=p/('daily-install-'+profile+'-r3');v=json.loads((f/'check.json').read_bytes())
        assert v['status']=='PASSED' and v['skipped']==0 and v['source_manifest_sha256']==identity['source_manifest_sha256']
        installed.append(dict(image=profile,status=v['status'],tests=v['tests'],skipped=v['skipped'],receipt_sha256=sha(f/'check.json'),raw_manifest_sha256=sha(f/'SHA256SUMS.json')))
    result=dict(candidate=identity,base_candidate=old.name,base_source_manifest_sha256=sha(old/'source-manifest.json'),rows=rows,
                strict_rule_values_equal=True,strict_files_unchanged=strict,
                cpu={k:cpu[k] for k in ('status','tests','failures','errors','skipped','seconds')},installed=installed,npu_verified=False)
    target=d/(revision.replace('-20261210','')+'-byte-comparison-20261210.json')
    target.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(candidate=revision,files=len(rows),changed=sum(r['status']!='UNCHANGED' for r in rows),product_changed=sum(r['scope']=='product' and r['status']!='UNCHANGED' for r in rows),report=str(target))))

if __name__=='__main__':main(*sys.argv[1:])
