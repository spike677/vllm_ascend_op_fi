"""Freeze only after the r2 originals cover all requested demonstrations."""
import argparse,hashlib,json,re,shutil,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r2-product-20261204'
TAG='blue-q38-a2-v1-p5-b1-20261204-r2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(review_paths,output):
    reviews=[json.loads(Path(p).read_bytes()) for p in review_paths]
    assert reviews and all(r['status'] in ('PASSED','FAILED_ORIGINALS_PRESERVED') for r in reviews),'ORIGINAL_REVIEWS_REQUIRED'
    identities={(r['source_commit'],r['implementation_sha256']) for r in reviews};assert len(identities)==1,'MIXED_PRODUCT_IDENTITIES'
    source,implementation=identities.pop()
    effects={r.get('optional_wheel_sha256') for r in reviews};assert len(effects)==1 and None not in effects,'FINAL_MEASUREMENT_WHEEL_IDENTITY_MUST_MATCH'
    effect_sha=effects.pop()
    expected=[r for r in json.loads((ROOT/'releases/yellow-handoff/p5-b1/demo/typical-rows.json').read_bytes())['rows'] if r.get('mechanism')]
    actual={(r['row'],r['mechanism']):r for review in reviews for r in review['rows']}
    required={7,14,18,40}
    assert required.issubset({row for row,name in actual}),'MANDATORY_PILOTS_OR_ROW40_MISSING'
    special_profiles={'text_1024_batch8_tokens4','text_8192_tokens4','text_1024_tokens16'}
    attempted_profiles={r.get('profile') or (r['rows'][0]['profile'] if r['rows'] else None) for r in reviews}
    assert special_profiles.issubset(attempted_profiles),'THREE_SPECIAL_WINDOWS_REQUIRED'
    for r in reviews:
        if r['status']!='PASSED':assert r['profile'] in special_profiles and r['originals_verified'] and r['isolation_removed']
    from tools.b1_r2.visual_template import VISUAL_NAMES
    assert VISUAL_NAMES.issubset({r['mechanism'] for review in reviews for r in review['rows']}),'VISUAL_NINE_MISSING'
    for n in (7,14,18):
        item=next(r for (row,name),r in actual.items() if row==n);assert item['r1_comparison']['status']=='EXACT_MATCH' and item['r1_hidden_exact']
    install=json.loads((DOC/'install-final.json').read_bytes());assert install['passed'] and install['exit_code']==0
    cpu=json.loads((DOC/'cpu.json').read_bytes())
    assert cpu['exit_code']==0
    counts=json.loads(re.search(r'CPU_RESULT=(\{[^\n]+\})',cpu['output'])[1]);assert counts['failures']==counts['errors']==0 and counts['tests']>=810
    protected=json.loads((DOC/'shared-byte-comparison.json').read_bytes());assert protected['status']=='ALL_PROTECTED_FILES_IDENTICAL_EXCEPT_APPROVED_B8_BOOTSTRAP' and all(r['identical'] and r['baseline_sha256']==r['candidate_sha256'] for r in protected['files'])
    assert [r['path'] for r in protected['approved_byte_changes']]==['src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/bootstrap.py']
    for item in protected['approved_byte_changes']:assert sha(ROOT/item['path'])==item['candidate_sha256']
    for item in protected['files']:
        assert sha(ROOT/item['path'])==item['candidate_sha256'],('PROTECTED_SOURCE_CHANGED_AFTER_REVIEW',item['path'])
    assert install['source_commit']==source
    optional_install=json.loads((DOC/'optional-install-final.json').read_bytes());assert optional_install['exit_code']==0
    optional_counts=json.loads(re.search(r'OPTIONAL_RESULT=(\{[^\n]+\})',optional_install['output'])[1])
    assert optional_counts['tests']>=26 and optional_counts['failures']==optional_counts['errors']==optional_counts['skipped']==0
    optional_installed=[v for n,v in optional_install['files'].items() if n.startswith('wheels/dcatpfi_effect-')]
    assert optional_installed==[effect_sha],'OPTIONAL_INSTALL_IDENTITY_MISMATCH'
    assert [v for n,v in install['inputs'].items() if n.startswith('optional/dcatpfi_effect-')]==[effect_sha]
    report= json.loads((DOC/'inference-report-final.json').read_bytes())
    assert report['expected']==31 and report['optional_wheel_sha256']==effect_sha,'REPORT_IDENTITY_OR_PLAN_MISMATCH'
    assert required.issubset({r['row'] for r in report['rows'] if not r.get('failed')}),'REPORT_PILOTS_MISSING'
    assert all(next(r for r in report['rows'] if r['row']==n).get('r1_answer_exact') for n in (7,14,18)),'R1_DEMO_ANSWER_COMPARISON_REQUIRED'
    special_review=json.loads((DOC/'special-profiles-evidence.json').read_bytes())
    assert {r['profile'] for r in special_review['windows']}==special_profiles
    assert all(r['status']=='PASSED' for r in special_review['windows'] if r['row']==10),'B8_FIX_AND_FORMAL_RETEST_REQUIRED'
    preserved=json.loads((DOC/'r1-freeze-preserved.json').read_bytes());assert len(preserved['files'])==12 and all(r['match'] for r in preserved['files'])
    for item in preserved['files']:assert sha(ROOT/'releases/yellow-handoff/p5-b1'/item['path'])==item['expected'],'R1_FROZEN_FILE_CHANGED'
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    candidate=ROOT/'experiments/q38_a2_full_20261201/evidence/b1-r2-batchfixed'
    candidate_manifest=json.loads((candidate/'candidate-manifest.json').read_bytes());assert candidate_manifest['source_commit']==source
    for name,digest in install['inputs'].items():
        candidate_file=candidate/name
        if candidate_file.is_file():assert sha(candidate_file)==digest,('INSTALLED_CANDIDATE_CHANGED',name)
    shutil.copytree(candidate,out/'candidate');shutil.copytree(candidate/'wheels',out/'wheels')
    shutil.copytree(ROOT/'.codex-tmp/r2opt2',out/'optional')
    optional_wheels=list((out/'optional').glob('*.whl'));assert len(optional_wheels)==1 and sha(optional_wheels[0])==effect_sha
    shutil.copytree(ROOT/'releases/blue-q38-a2-v1-p5-b1-20261203/native',out/'native')
    (out/'registration').mkdir();shutil.copyfile(ROOT/'.codex-tmp/b1-r2/visual-bf/formal-registry.json',out/'registration/formal-registry.json')
    registry=json.loads((out/'registration/formal-registry.json').read_bytes());assert registry['implementation_sha256']==implementation
    for k,n in dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so').items():assert sha(out/'native'/n)==registry['native_sha256'][k]
    shutil.copytree(DOC,out/'docs');(out/'reports').mkdir()
    for p in review_paths:shutil.copyfile(p,out/'reports'/Path(p).name)
    history=out/'docs/history';history.mkdir()
    for p in list((out/'docs').iterdir()):
        if p.is_file() and (p.name.startswith('inference-report-') and p.stem!='inference-report-final'
                           or '-before-nonfinite-fix' in p.name or '-before-batch-fix' in p.name
                           or p.name in ('text3-a2-review.json','visual-a2-review.json','visual-summary.md','text3-final-02-container-logs.json','visual-final-02-container-logs.json','state.json')):
            p.rename(history/p.name)
    evidence_index=[]
    for source_info in report['sources']:
        original=(ROOT/source_info['originals_root']).resolve();collection=json.loads((original.parent/'collection.json').read_bytes())
        tested_manifest=json.loads((original/'source/manifest.json').read_bytes())
        assert sha(ROOT/'tools/b1_r2/demo.py')==tested_manifest['demo.py']['sha256'],'DEMO_CHANGED_AFTER_A2'
        if 'special_demo.py' in tested_manifest:assert sha(ROOT/'tools/b1_r2/special_demo.py')==tested_manifest['special_demo.py']['sha256']
        kind=json.loads((original/'source/job.json').read_bytes())['kind']
        assert kind in ('batch','8k','communication','text3','visual')
        # Short package paths also work with the default Windows path limit.
        # The exact remote window identity remains in the archive index.
        target=out/'evidence'/kind;target.mkdir(parents=True)
        for directory in original.glob('row-*'):
            if directory.is_dir():shutil.copytree(directory,target/directory.name)
        for name in ('summary.json','state.json','launch.json','vllm-command.sh'):
            if (original/name).is_file():shutil.copyfile(original/name,target/name)
        for name in ('measurement-control','batch-canary-capture.json','census.json','configured.json','frontend-l3.json'):
            source_file=original/'service'/name;dest=target/'service'/name;dest.parent.mkdir(exist_ok=True)
            if source_file.is_dir():shutil.copytree(source_file,dest)
            elif source_file.is_file():shutil.copyfile(source_file,dest)
        if (original/'container-log-supplement').is_dir():shutil.copytree(original/'container-log-supplement',target/'container-log-supplement')
        if (original/'row6-evidence').is_dir():shutil.copytree(original/'row6-evidence',target/'row6-evidence')
        if json.loads((original/'source/job.json').read_bytes())['kind'] in ('batch','8k','communication'):
            shutil.copyfile(original.parent/'originals.tar.gz',target/'full-originals.tar.gz')
        shutil.copyfile(original.parent/'collection.json',target/'full-originals-manifest.json')
        (target/'source').mkdir()
        for name in ('job.json','manifest.json','demo.py','special_demo.py','window.py','long-prompt.json'):
            if (original/'source'/name).is_file():shutil.copyfile(original/'source'/name,target/'source'/name)
        evidence_index.append(dict(directory=target.relative_to(out).as_posix(),window=Path(collection['root']).name,full_originals=collection['root']+'/originals.tar.gz',full_originals_sha256=collection['archive_sha256'],review=source_info['review'],note='Package contains row outputs, measurement control traces, census and container logs. Full product control archives remain in the preserved originals archive.'))
    (out/'evidence/index.json').write_text(json.dumps(evidence_index,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (out/'docs/README.md').write_text('# r2 交付文档\n\n先读 `startup-and-operation.md` 和五种 profile 的 `manual/`，实测报告为 `inference-report-final.md`。`reports/` 为最终同包回执，逐行原件及完整归档索引在发行目录的 `evidence/`。`history/` 保留修正前和中途状态，不作为最终包验收结论。截图仍等待负责人确认。\n',encoding='utf8')
    (out/'tools').mkdir()
    for n in ('prepare_deployment.py','host_setup.py','review_window.py'):shutil.copyfile(ROOT/'tools/b1_r2'/n,out/'tools'/n)
    shutil.copyfile(ROOT/'tools/merge_cfe.py',out/'tools/merge_cfe.py')
    (out/'demo').mkdir();shutil.copyfile(ROOT/'tools/b1_r2/demo.py',out/'demo/demo.py')
    shutil.copyfile(ROOT/'tools/b1_r2/special_demo.py',out/'demo/special_demo.py')
    plan=json.loads((ROOT/'releases/yellow-handoff/p5-b1/demo/typical-rows.json').read_bytes())
    for row in plan['rows']:
        if row.get('mechanism'):
            if (row['row'],row['mechanism']) not in actual:
                failed=next((r for r in report['rows'] if r['row']==row['row'] and r.get('failed')),None)
                row.update(status='FAILED_ORIGINALS_PRESERVED' if failed else 'AWAIT_OWNER_MANUAL_SCREENSHOT_TEST',evidence_review='reports/' if failed else None)
                continue
            item=actual[row['row'],row['mechanism']];row.update(status='R2_A2_ORIGINALS_REVIEWED',answer_changed=item['answer_changed'],measurement=item.get('summary'),evidence_review='reports/')
            measured=item.get('summary')
            if measured and measured['nonfinite_count']:
                row.update(display='非有限 logits 与回答对比',reason='完整 rank-local logits 统计；NLL/PPL 不可定义时保留 null。')
            elif measured:
                row.update(display='NLL/PPL 与回答对比',reason='原四题、相同前缀逐位置测量；NLL 下降不称为退化，回答是否错误另作审阅。')
            else:
                row.update(display='回答对比及命中/恢复证据',reason='本 profile 当前没有 NLL/PPL 测量；短回答是否变化见 answer_changed，不以命中计数代替效果。')
    (out/'demo/typical-rows.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    import base64
    from tools.effect_visual_runner import fixture_images
    (out/'demo/image.png').write_bytes(base64.b64decode(fixture_images()[0][0].split(',',1)[1]))
    (out/'demo/requests').mkdir();ids=json.loads((ROOT/'.codex-tmp/r2-cpu/long-prompt.json').read_bytes());assert len(ids)==4608
    (out/'demo/requests/row6.json').write_text(json.dumps(dict(model='acceptance',prompt=ids,temperature=0,seed=42,max_tokens=4))+'\n')
    from dcatpfi_effect.questions import manifest as question_manifest
    for row,prompt,tokens in [(10,[q['prompt'] for q in question_manifest('extension8')['questions']],4),(38,'Sort 3, 1, 2 in ascending order. Reply with only the numbers.',16)]:
        (out/f'demo/requests/row{row}.json').write_text(json.dumps(dict(model='acceptance',prompt=prompt,temperature=0,seed=42,max_tokens=tokens))+'\n')
    for source_info in report['sources']:
        original=ROOT/source_info['originals_root']
        for row in (6,10,38):
            for request in original.glob(f'row-{row}-*/request.json'):
                assert json.loads(request.read_bytes())==json.loads((out/f'demo/requests/row{row}.json').read_bytes()),'SPECIAL_REQUEST_CHANGED'
                shutil.copyfile(request,out/f'demo/requests/row{row}.json')
    shutil.copyfile(ROOT/'.codex-tmp/r2-cpu/long-prompt.json',out/'demo/long-prompt.json')
    shutil.copyfile(ROOT/'.codex-tmp/b1-r2/batch-fixed-final-originals/replay/service/cfe.cnf',out/'demo/registered.cfe')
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
case "$1" in 6|10|38) SCRIPT=special_demo.py;; *) SCRIPT=demo.py;; esac
exec /opt/dcatpfi-r2/venv/bin/python "$HERE/$SCRIPT" "$1" \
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
    manifest=dict(status='P5_B1_R2_VERIFIED',tag=TAG,source_commit=source,implementation_sha256=implementation,runtime_sha256=registry['runtime_sha256'],optional_wheel_sha256=effect_sha,optional_source_commit=json.loads((out/'optional/build.json').read_bytes())['source_commit'],planned_rows=31,reviewed_rows=report['covered'],pending_manual_rows=report['pending_manual'],visual_variants=9,files=files,qualification='A2 only; no new A3 registration',release_gate='owner revision 2026-12-04: mandatory pilots + visual9 + row40 + three special-window originals including repaired B8 passed; remaining text manual',notes=['Screenshots require owner confirmation.','Restart host_setup.sh; validate Yellow ELF T1/T2 with legacy duplicate CFE.'])
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (out/'SHA256SUMS').write_text(''.join(x['sha256']+'  '+x['path']+'\n' for x in files)+sha(out/'manifest.json')+'  manifest.json\n')
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out).as_posix())
    return dict(status='PACKED_NOT_TAGGED',tag=TAG,source_commit=source,zip_path=str(archive),zip_sha256=sha(archive),manifest_sha256=sha(out/'manifest.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--review',action='append',required=True);p.add_argument('--output',required=True);a=p.parse_args();print(json.dumps(build(a.review,a.output)))
