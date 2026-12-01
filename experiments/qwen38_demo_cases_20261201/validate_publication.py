"""Validate precisely selected public artifacts before staging, never raw data."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

HERE=Path(__file__).resolve().parent
NAMES=['README.md','QWEN38_THREE_FAULT_CASES.md','capture_plan_mix_20261201.md',
       'mix-delivery.json','mix-isolation.json','mix-product-byte-comparison.json',
       'raw-storage.json','l1-controls.json','g22-runtime-manifest.json','g22-selection.json','cpu-checks.json',
       'mix-attempts.json','first-token-map.json','token-decoding.json','request-id-source.json','capture-runtime-comparison.json','raw-remote-verification.json','window-release-verification.json','.gitignore','.gitattributes']
SECRET=re.compile(rb'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}')
SCRIPTS=('analyze_mix analyze_tensor_evidence analyze_rejected_case tensor_evidence test_tensor_evidence test_batch_tensor_join alias_mix_statistics alias_trace test_alias_observer answer_review collect_mix cpu_checks demo_probe evidence fault33_operator '
         'mix_alias_probe mix_statistics observer_compat review_demo review_mix run_demo_case '
         'test_answer_review test_demo_review test_mix_statistics test_observer_compat test_repage '
         'validate_publication write_mix_report').split()


def selected():
    return sorted(set([HERE/n for n in NAMES]+[HERE/(n+'.py') for n in SCRIPTS]+
                      [p for p in (HERE/'g22_source').rglob('*') if p.is_file() and '__pycache__' not in p.parts]+
                      list((HERE/'artifacts').glob('*'))))


def main():
    files=selected();checks=[]
    for h in ('h22','h23','h26'):
        review=json.loads((HERE/'artifacts'/(h+'-review.json')).read_bytes())
        assert review['tensor_effects_sha256']==hashlib.sha256((HERE/'artifacts'/(h+'-tensor-effects.json')).read_bytes()).hexdigest(),('EFFECT_REFERENCE_SHA',h)
    for p in files:
        assert p.is_file(),p
        raw=p.read_bytes()
        assert len(raw)<=50_000_000,('RELEASE_ASSET_REQUIRED',str(p),len(raw))
        assert not SECRET.search(raw),('CREDENTIAL_PATTERN',str(p))
        assert p.name not in ('report.json','source.tar.gz','qualified.json')
        assert p.suffix not in ('.bin','.pt','.pth','.npy','.npz') and not p.name.endswith('.tar.gz'),('RAW_TENSOR_OR_ARCHIVE',p)
        if p.suffix=='.zip':
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None
                manifest=json.loads(z.read('MANIFEST.json'))
                assert set(z.namelist())==set(manifest)|{'MANIFEST.json'},('UNMANIFESTED_ZIP_MEMBER',p)
                for n in z.namelist():
                    assert not n.startswith('/') and '..' not in Path(n).parts
                    assert Path(n).name not in ('report.json','source.tar.gz','qualified.json')
                    assert Path(n).suffix=='.json',('NON_STATISTICS_ZIP_MEMBER',p,n)
                    b=z.read(n);assert not SECRET.search(b),('ZIP_CREDENTIAL_PATTERN',p,n)
                    if n in manifest:
                        assert len(b)==manifest[n]['bytes'] and hashlib.sha256(b).hexdigest()==manifest[n]['sha256']
        if p.suffix=='.md':
            for link in re.findall(r'\]\(([^)]+)\)',raw.decode('utf-8')):
                if '://' in link or link.startswith('#'):continue
                assert (p.parent/link.split('#')[0]).exists(),('BROKEN_LINK',p,link)
        checks.append(dict(path=p.relative_to(HERE).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    readme=HERE.parents[1]/'README.md'
    checks.append(dict(path='../../README.md',bytes=readme.stat().st_size,sha256=hashlib.sha256(readme.read_bytes()).hexdigest()))
    (HERE/'SHA256SUMS').write_bytes((''.join(x['sha256']+'  '+x['path']+'\n' for x in checks)).encode())
    (HERE/'publication-validation.json').write_bytes((json.dumps(dict(passed=True,files=checks,zip_integrity=True,
        links=True,credential_pattern_scan=True,raw_reports_excluded=True),indent=2)+'\n').encode())
    print(json.dumps(dict(passed=True,files=len(checks),total_bytes=sum(x['bytes'] for x in checks)),indent=2))


if __name__=='__main__':main()
