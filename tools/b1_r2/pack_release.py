"""Freeze only after the r2 originals cover all requested demonstrations."""
import argparse,hashlib,json,re,shutil,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r2-product-20261204'
TAG='blue-q38-a2-v1-p5-b1-20261204-r2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(review_paths,output):
    reviews=[json.loads(Path(p).read_bytes()) for p in review_paths]
    assert reviews and all(r['status']=='PASSED' for r in reviews),'ALL_ORIGINAL_REVIEWS_MUST_PASS'
    identities={(r['source_commit'],r['implementation_sha256']) for r in reviews};assert len(identities)==1,'MIXED_PRODUCT_IDENTITIES'
    source,implementation=identities.pop()
    effects={r.get('optional_wheel_sha256') for r in reviews};assert len(effects)==1 and None not in effects,'FINAL_MEASUREMENT_WHEEL_IDENTITY_MUST_MATCH'
    effect_sha=effects.pop()
    expected=[r for r in json.loads((ROOT/'releases/yellow-handoff/p5-b1/demo/typical-rows.json').read_bytes())['rows'] if r.get('mechanism')]
    actual={(r['row'],r['mechanism']):r for review in reviews for r in review['rows']}
    missing=[(r['row'],r['mechanism']) for r in expected if (r['row'],r['mechanism']) not in actual]
    assert not missing,('DEMONSTRATIONS_MISSING',missing)
    from tools.b1_r2.visual_template import VISUAL_NAMES
    assert VISUAL_NAMES.issubset({r['mechanism'] for review in reviews for r in review['rows']}),'VISUAL_NINE_MISSING'
    for n in (7,14,18):
        item=next(r for (row,name),r in actual.items() if row==n);assert item['r1_comparison']['status']=='EXACT_MATCH' and item['r1_hidden_exact']
    install=json.loads((DOC/'install-final.json').read_bytes());assert install['passed'] and install['exit_code']==0
    cpu=json.loads((DOC/'cpu.json').read_bytes())
    assert cpu['exit_code']==0
    counts=json.loads(re.search(r'CPU_RESULT=(\{[^\n]+\})',cpu['output'])[1]);assert counts['failures']==counts['errors']==0 and counts['tests']>=804
    protected=json.loads((DOC/'shared-byte-comparison.json').read_bytes());assert protected['status']=='ALL_PROTECTED_FILES_BYTE_IDENTICAL' and all(r['identical'] and r['baseline_sha256']==r['candidate_sha256'] for r in protected['files'])
    assert install['source_commit']==source
    optional_install=json.loads((DOC/'optional-install-final.json').read_bytes());assert optional_install['exit_code']==0
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    candidate=ROOT/'experiments/q38_a2_full_20261201/evidence/b1-r2-final-candidate'
    candidate_manifest=json.loads((candidate/'candidate-manifest.json').read_bytes());assert candidate_manifest['source_commit']==source
    for name,digest in install['inputs'].items():
        candidate_file=candidate/name
        if candidate_file.is_file():assert sha(candidate_file)==digest,('INSTALLED_CANDIDATE_CHANGED',name)
    shutil.copytree(candidate,out/'candidate');shutil.copytree(candidate/'wheels',out/'wheels')
    shutil.copytree(ROOT/'.codex-tmp/r2opt2',out/'optional')
    optional_wheels=list((out/'optional').glob('*.whl'));assert len(optional_wheels)==1 and sha(optional_wheels[0])==effect_sha
    shutil.copytree(ROOT/'releases/blue-q38-a2-v1-p5-b1-20261203/native',out/'native')
    (out/'registration').mkdir();shutil.copyfile(ROOT/'.codex-tmp/b1-r2/visual-final-02/formal-registry.json',out/'registration/formal-registry.json')
    registry=json.loads((out/'registration/formal-registry.json').read_bytes());assert registry['implementation_sha256']==implementation
    for k,n in dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so').items():assert sha(out/'native'/n)==registry['native_sha256'][k]
    shutil.copytree(DOC,out/'docs');(out/'reports').mkdir()
    for p in review_paths:shutil.copyfile(p,out/'reports'/Path(p).name)
    (out/'tools').mkdir()
    for n in ('prepare_deployment.py','host_setup.py','review_window.py'):shutil.copyfile(ROOT/'tools/b1_r2'/n,out/'tools'/n)
    shutil.copyfile(ROOT/'tools/merge_cfe.py',out/'tools/merge_cfe.py')
    (out/'demo').mkdir();shutil.copyfile(ROOT/'tools/b1_r2/demo.py',out/'demo/demo.py')
    plan=json.loads((ROOT/'releases/yellow-handoff/p5-b1/demo/typical-rows.json').read_bytes())
    for row in plan['rows']:
        if row.get('mechanism'):
            item=actual[row['row'],row['mechanism']];row.update(status='R2_A2_ORIGINALS_REVIEWED',answer_changed=item['answer_changed'],measurement=item.get('summary'),evidence_review='reports/')
    (out/'demo/typical-rows.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    import base64
    from tools.effect_visual_runner import fixture_images
    (out/'demo/image.png').write_bytes(base64.b64decode(fixture_images()[0][0].split(',',1)[1]))
    (out/'demo/requests').mkdir();ids=json.loads((ROOT/'.codex-tmp/r2-cpu/long-prompt.json').read_bytes());assert len(ids)==4608
    (out/'demo/requests/row6.json').write_text(json.dumps(dict(model='acceptance',prompt=ids,temperature=0,seed=42,max_tokens=4))+'\n')
    shutil.copyfile(ROOT/'.codex-tmp/r2-cpu/long-prompt.json',out/'demo/long-prompt.json')
    shutil.copyfile(ROOT/'.codex-tmp/b1-r2/text3-final-02-originals/replay/service/cfe.cnf',out/'demo/registered.cfe')
    (out/'host-entry').mkdir()
    wrapper='#!/bin/sh\nexec /opt/dcatpfi-r2/venv/bin/python -m dcatpfi_tools.registry "$@"\n'
    (out/'host-entry/dcatpfi-registry').write_text(wrapper,newline='\n')
    simulator='#!/opt/dcatpfi-r2/venv/bin/python\nimport sys\nfrom pathlib import Path\nfrom dcatpfi_tools.legacy_entry import main\nraise SystemExit(main([str(Path(__file__).with_name("cfe.cnf")), *sys.argv[1:]]))\n'
    (out/'host-entry/dcat').write_text(simulator,newline='\n')
    shutil.copyfile(out/'demo/registered.cfe',out/'host-entry/cfe.cnf')
    demo_script="""#!/bin/sh
set -eu
[ "$#" -eq 1 ] || { echo 'usage: demo.sh <library-row>' >&2; exit 2; }
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec /opt/dcatpfi-r2/venv/bin/python "$HERE/demo.py" "$1" \
  --entry /opt/tool_0113_r2/dcat/dcat --python /opt/dcatpfi-r2/venv/bin/python \
  --output "/opt/dcatpfi-r2/evidence/demo-row$1-$(date +%s)"
"""
    (out/'demo/demo.sh').write_text(demo_script,newline='\n')
    for action in ('host_setup','rollback'):
        header="""#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON=${KIT_PYTHON:-}
if [ -z "$PYTHON" ]; then
  for candidate in python3.12 python3.11 python3.10 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys;sys.exit(sys.version_info<(3,10))' 2>/dev/null; then
      PYTHON=$(command -v "$candidate"); break
    fi
  done
fi
if [ -z "$PYTHON" ] || ! "$PYTHON" -c 'import sys;sys.exit(sys.version_info<(3,10))'; then
  echo 'PYTHON_3_10_REQUIRED: choose an existing >=3.10 interpreter with KIT_PYTHON; do not replace system Python.' >&2
  exit 5
fi
"""
        (out/'tools'/('host_setup.sh' if action=='host_setup' else 'rollback.sh')).write_text(header+'exec "$PYTHON" "$HERE/host_setup.py" '+('setup' if action=='host_setup' else 'rollback')+' "$@"\n',newline='\n')
    for p in out.rglob('*'):
        if p.is_file() and p.suffix in ('.sh',):p.chmod(0o755)
    files=[dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file()]
    manifest=dict(status='P5_B1_R2_VERIFIED',tag=TAG,source_commit=source,implementation_sha256=implementation,runtime_sha256=registry['runtime_sha256'],optional_wheel_sha256=effect_sha,optional_source_commit=json.loads((out/'optional/build.json').read_bytes())['source_commit'],rows=31,visual_variants=9,files=files,qualification='A2 only; no new A3 registration',notes=['Screenshots require owner confirmation.','Restart host_setup.sh; validate Yellow ELF T1/T2 with legacy duplicate CFE.'])
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (out/'SHA256SUMS').write_text(''.join(x['sha256']+'  '+x['path']+'\n' for x in files)+sha(out/'manifest.json')+'  manifest.json\n')
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out).as_posix())
    return dict(status='PACKED_NOT_TAGGED',tag=TAG,source_commit=source,zip_path=str(archive),zip_sha256=sha(archive),manifest_sha256=sha(out/'manifest.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--review',action='append',required=True);p.add_argument('--output',required=True);a=p.parse_args();print(json.dumps(build(a.review,a.output)))
