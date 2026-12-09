"""Generate B's byte boundary, wheel dependency and per-file review records."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
BASE='659d0fb4'
ALLOWED={'runtime.py','contract_observer.py','foundation_binding.py','foundation_protocol.py'}
ADDED={'runner_adapters.py','runner_control.py','runner_source_contracts.py',
       'reviewed_runner_contracts.py','component_interfaces.py','component_profile.py'}


def sha(raw):return hashlib.sha256(raw).hexdigest()


def main(revision):
    candidate=ROOT/'.codex-tmp/contracts-candidates'/revision
    manifest=json.loads((candidate/'source-manifest.json').read_bytes())
    for name,digest in manifest.items():
        assert sha((ROOT/name).read_bytes())==digest, ('CANDIDATE_STALE',name)
    baseline=json.loads((DOCS/'a2-component-model-20261209/product-unchanged-and-cpu.json').read_bytes())['protected_files']
    unchanged={};changed=[]
    for name,digest in baseline.items():
        actual=sha((ROOT/name).read_bytes())
        if actual==digest:unchanged[name]=actual
        else:
            assert name.startswith('fault_injection/b3/') and Path(name).name in ALLOWED, ('UNAPPROVED_CHANGE',name)
            changed.append(dict(path=name,before=digest,after=actual))
    product={n:h for n,h in manifest.items() if n.startswith(('fault_injection/','dcatpfi_tools/','src/'))}
    additions=set(product)-set(baseline)
    # The older proof need not list all installed extensions. Compare those to
    # the approved commit, not to an inferred empty file.
    for name in sorted(additions):
        prior=subprocess.run(['git','show',BASE+':'+name],cwd=ROOT,capture_output=True)
        if prior.returncode==0:
            assert sha(prior.stdout)==product[name], ('UNAPPROVED_NON_B3_CHANGE',name)
            unchanged[name]=product[name]
        else:
            assert name.startswith('fault_injection/b3/') and Path(name).name in ADDED, ('UNAPPROVED_ADDITION',name)
            changed.append(dict(path=name,before=None,after=product[name]))
    old=subprocess.check_output(['git','show',BASE+':fault_injection/b3/runtime.py'],cwd=ROOT)
    new=(ROOT/'fault_injection/b3/runtime.py').read_bytes()
    def block(raw,name):
        node=next(n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef) and n.name==name)
        return b''.join(raw.splitlines(keepends=True)[node.lineno-1:node.end_lineno])
    assert block(old,'Consumption')==block(new,'Consumption'), 'CONSUMPTION_CHANGED'
    def methods(raw):
        cls=next(n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef) and n.name=='Runtime')
        return {n.name:ast.dump(n) for n in cls.body if isinstance(n,ast.FunctionDef)}
    old_methods,new_methods=methods(old),methods(new)
    different=[n for n in set(old_methods)|set(new_methods) if old_methods.get(n)!=new_methods.get(n)]
    assert set(different)=={'_pin_control_boundaries','_identity_current','clean'}, different
    with zipfile.ZipFile(next(candidate.glob('*.whl'))) as wheel:
        metadata=wheel.read(next(n for n in wheel.namelist() if n.endswith('/METADATA'))).decode()
        requirements=[x for x in metadata.splitlines() if x.startswith('Requires-Dist:')]
        assert not requirements, requirements
        atk=[]
        for name in wheel.namelist():
            if not name.endswith('.py'):continue
            for node in ast.walk(ast.parse(wheel.read(name))):
                imports=([node.module or ''] if isinstance(node,ast.ImportFrom) else
                         [a.name for a in node.names] if isinstance(node,ast.Import) else [])
                atk.extend((name,value) for value in imports if value.split('.')[0].lower() in ('atk','msprobe'))
        assert not atk,atk
    for row in changed:
        path=ROOT/row['path'];row['lines']=len(path.read_bytes().splitlines())
        row['category']=('generated_contract' if path.name=='reviewed_runner_contracts.py' else
                         'metadata_only' if path.name.startswith('component_') else 'runner_adaptation')
        diff=subprocess.check_output(['git','diff',BASE,'--numstat','--',row['path']],cwd=ROOT).decode().strip()
        row['diff_numstat']=diff or str(row['lines'])+'\t0\t'+row['path']
    report=dict(status='PASSED',base_commit=BASE,candidate=revision,changed_files=sorted(changed,key=lambda x:x['path']),
                unchanged_files=unchanged,consumption_byte_sha256=sha(block(new,'Consumption')),
                runtime_changed_methods=sorted(different),wheel_requires_dist=requirements,atk_imports=atk,
                candidate_identity=json.loads((candidate/'prepare.json').read_bytes()),qualification_granted=False)
    (DOCS/'b-product-byte-review-20261209.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    from component_change_impact import impact
    result=impact([r['path'] for r in changed])
    (DOCS/'b-change-impact-20261209.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(changed=len(changed),unchanged=len(unchanged),impact=result['decision'],unmapped=result['unmapped'])))


if __name__=='__main__':main(sys.argv[1])
