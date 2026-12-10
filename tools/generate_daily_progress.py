"""Derive daily-plan progress from fixed candidate and local check receipts."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs/v1.1-20261206/entry-audit-20261207'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    windows=[json.loads(p.read_bytes()) for p in (ROOT/'.codex-tmp/daily-20261209').glob('w*/observed-state.json')]
    window=max(windows,key=lambda w:w.get('started_at','')) if windows else None
    revision=window.get('candidate','daily-r1-20261209') if window else 'daily-r1-20261209'
    assert revision.replace('-','').isalnum(),'CANDIDATE_NAME'
    candidate=ROOT/'.codex-tmp/contracts-candidates'/revision
    previous=json.loads((DOCS/'daily-capability-state-20261209.json').read_bytes())
    cpu=json.loads((candidate/'cpu.json').read_bytes())
    manifest=json.loads((candidate/'source-manifest.json').read_bytes())
    product={n:h for n,h in manifest.items() if n.startswith(('fault_injection/','dcatpfi_tools/','src/'))}
    source_root=ROOT if revision=='daily-r1-20261209' else candidate/'source'
    drift=[n for n,h in product.items() if sha(source_root/n)!=h]
    installed=[]
    for folder in sorted(candidate.glob('daily-install-*')):
        if not folder.is_dir() or not (folder/'check.json').exists():
            continue
        check=json.loads((folder/'check.json').read_bytes())
        hashes=json.loads((folder/'SHA256SUMS.json').read_bytes())
        for name,expected in hashes.items():
            assert sha(folder/name)==expected, (folder,name)
        installed.append(dict(attempt=folder.name,report=folder.relative_to(ROOT).as_posix(),
            receipt_sha256=sha(folder/'check.json'), originals_manifest_sha256=sha(folder/'SHA256SUMS.json'),
            **{k:check[k] for k in ('status','tests','errors','failures','skipped','source_imports')}))
    p3=json.loads((DOCS/'p3-offline-rule-candidates-20261209.json').read_bytes())
    current_checks=[r for r in installed if r['attempt'].endswith('-r3')]
    ready=len(current_checks)==2 and all(r['status']=='PASSED' and r['tests']==17 and not r['skipped'] and not r['source_imports'] for r in current_checks)
    windows=[json.loads(p.read_bytes()) for p in (ROOT/'.codex-tmp/daily-20261209').glob('w*/observed-state.json')]
    window=max(windows,key=lambda w:w.get('started_at','')) if windows else None
    active=window is not None and not window.get('window_closed',False)
    items=[]
    window_reviews=[]
    for item_path in sorted((ROOT/'.codex-tmp/daily-20261209').glob('w*/items-progress.json')):
        review_path=item_path.parent/'independent-review.json'
        reviewed=json.loads(review_path.read_bytes()) if review_path.exists() else {}
        if reviewed:
            observed=json.loads((item_path.parent/'observed-state.json').read_bytes())
            assert reviewed['source_manifest_sha256']==observed['source_manifest_sha256']
            window_reviews.append(dict(window=item_path.parent.name,
                status=reviewed['status'],receipt_sha256=sha(review_path),
                teardown_complete=reviewed.get('teardown_complete'),
                teardown_failure_count=len(reviewed.get('teardown_failures',[])),
                teardown_reason='SERVICE_RESTORE_FAILED' if reviewed.get('teardown_failures') else None,
                evidence=review_path.relative_to(ROOT).as_posix()))
        for row in json.loads(item_path.read_bytes()):
            checked=reviewed.get('results',{}).get(row['name'])
            if checked:
                row.update(status=checked['status'],independent_review_sha256=sha(review_path))
            item_state=json.loads((item_path.parent/'observed-state.json').read_bytes())
            items.append(dict(window=item_path.parent.name,candidate=item_state['candidate'],source_manifest_sha256=item_state['source_manifest_sha256'],**row))
    authorization=DOCS/'transfer-authorization-20261210.json'
    failures=[dict(window=p.parent.name,**row) for p in sorted((ROOT/'.codex-tmp/daily-20261209').glob('w*/failure-progress.json')) for row in json.loads(p.read_bytes())]
    parallel_path=DOCS/'p3-parallel-work-20261210.json'
    parallel=json.loads(parallel_path.read_bytes()) if parallel_path.exists() else None
    state=dict(updated_at=datetime.now(timezone.utc).isoformat(), generated_by='tools/generate_daily_progress.py',
        authority_sha256=previous['authority_sha256'],P3_addendum_sha256=previous['P3_addendum_sha256'],
        phase='P2' if ready else 'P1',status=('DEVICE_WINDOW_RUNNING' if active else 'DEVICE_WINDOW_CLOSED' if window else 'READY_FOR_DEVICE_WINDOW') if ready else 'INSTALLATION_RETEST_PENDING',
        candidate=dict(name=revision,source_byte_check_root=str(source_root),source_files=len(manifest),source_manifest_sha256=sha(candidate/'source-manifest.json'),
            wheel_sha256=sha(next(candidate.glob('*.whl'))),input_archive_sha256=sha(candidate/'input.tar.gz'),
            local_product_drift=drift),window=window,
        per_item=items,failed_items=failures,window_reviews=window_reviews,P3_parallel_additions=parallel,tests=dict(cpu={k:cpu[k] for k in ('status','tests','failures','errors','skipped','seconds')},
            cpu_receipt_sha256=sha(candidate/'cpu.json'),installed=installed),
        steps=[dict(id='P1',status='INSTALLATION_VERIFIED' if ready else 'CPU_PASSED_INSTALLATION_FIXTURES_MISSING'),
            dict(id='P2',status='RUNNING' if active else 'REVIEW_WINDOW' if window else 'READY' if ready else 'WAITING_P1',windows_started=len(windows)),
            dict(id='P3',status='STRUCTURAL_LOOP_AND_BACKEND_ADAPTATION_PENDING',historical_equivalence=p3['equivalence']['status'],
                public_names=p3['equivalence']['public_names'],rank_recipe_rows=len(p3['equivalence']['rows']),
                native_missing_declarations=sum(r['missing_live_target_declaration'] for r in p3['equivalence']['rows']),
                source='p3-offline-rule-candidates-20261209.json',source_sha256=sha(DOCS/'p3-offline-rule-candidates-20261209.json'),
                product_integrated=False,device_confirmation=False,
                effective_plan='p3-qwen4-prerequisites-20261210.md',
                effective_plan_sha256=sha(DOCS/'p3-qwen4-prerequisites-20261210.md'),
                legacy_attribute_prototype_is_current_rule=False,
                quant_qsa_classification='INJECTION_TOOL_ADAPTATION_GAPS_NOT_MISSING_FRAMEWORK_COMPUTATION',
                sequence=['P2','P3-a structural loop and Qwen3.8 parity','P3-b nested observation and dataflow rules',
                          'Qwen4 readonly observation','classified backend adaptation','Qwen4 daily injection']),dict(id='P4',status='PENDING')],
        next_action=('Monitor active P2 window and review originals' if active else
            'P2 window closed; retain per-window reviews. P3 core live binding and role-trial confirmation remain.' if window else
            'Start authorized P2 window' if ready else 'Run scoped image-dependent checks'),
        upload_approval=dict(status='LONG_TERM_AUTHORIZED',authority_file=authorization.name,authority_sha256=sha(authorization),
            offline_fixture_bundle='NOT_UPLOADED_BY_OWNER_REQUEST',scope='Project files and approved P1-P4 windows on 124 /home/dcat-*; until revoked'),
        tags=False,LATEST_changed=False,L3_granted=False)
    assert not drift,drift
    (DOCS/'daily-capability-state-20261209.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    current='无' if not window else str(window.get('container'))+' / '+str(window.get('profile'))+' / '+str(window.get('status'))
    lines=['# P2 逐项进度（自动生成）','','截至 '+state['updated_at']+'。控制器通过与独立复核分开；空缺指标不记为零。',
        '','当前窗口：'+current+'。下表按完成项列出，尚未完成的项不计通过。','',
        '| 窗口 | 名字 | 执行记录 | 回答变化 | inject/clean 秒 | ΔNLL | PPL 比值 | 测量状态 |',
        '|---|---|---|---|---:|---:|---:|---|']
    for row in items:
        lines.append('| '+ ' | '.join([row['window'],row['name'],row['status'],str(row['answer_changed']),
            f"{row['inject_seconds']:.3f}/{row['clean_seconds']:.3f}",str(row['delta_nll']) if row['delta_nll'] is not None else '待测' if row['measurement_status'].startswith('PENDING') else '未定义',
            str(row['ppl_ratio']) if row['ppl_ratio'] is not None else '待测' if row['measurement_status'].startswith('PENDING') else '未定义',row['measurement_status']])+' |')
    lines+=['','## 失败项（不计通过）','','| 窗口 | 名字 | 首次错误 | clean 返回码 | 恢复已证明 |','|---|---|---|---:|---|']
    for row in failures:
        lines.append('| '+' | '.join([row['window'],row['name'],str(row['record'].get('first_error')),str(row['clean_exit']),str(row['record'].get('recovery_proven'))])+' |')
    lines+=['','## 窗口收尾复核','','逐项数值恢复通过不代替窗口服务恢复检查。原始错误留在复核回执中。','',
        '| 窗口 | 独立复核状态 | 收尾完成 | 服务恢复异常数 | 回执 SHA256 |',
        '|---|---|---|---:|---|']
    for row in window_reviews:
        lines.append('| '+' | '.join([row['window'],row['status'],str(row['teardown_complete']),
            str(row['teardown_failure_count']),row['receipt_sha256']])+' |')
    (DOCS/'daily-p2-progress-20261210.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=state['status'],cpu=state['tests']['cpu'],installed=installed,product_drift=drift),ensure_ascii=False))


if __name__=='__main__':
    main()
