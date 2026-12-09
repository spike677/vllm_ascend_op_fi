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
    candidate=ROOT/'.codex-tmp/contracts-candidates/daily-r1-20261209'
    previous=json.loads((DOCS/'daily-capability-state-20261209.json').read_bytes())
    cpu=json.loads((candidate/'cpu.json').read_bytes())
    manifest=json.loads((candidate/'source-manifest.json').read_bytes())
    product={n:h for n,h in manifest.items() if n.startswith(('fault_injection/','dcatpfi_tools/','src/'))}
    drift=[n for n,h in product.items() if sha(ROOT/n)!=h]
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
    r2=[r for r in installed if r['attempt'].endswith('-r2')]
    ready=len(r2)==2 and all(r['status']=='PASSED' and not r['skipped'] and not r['source_imports'] for r in r2)
    state=dict(updated_at=datetime.now(timezone.utc).isoformat(), generated_by='tools/generate_daily_progress.py',
        authority_sha256=previous['authority_sha256'],P3_addendum_sha256=previous['P3_addendum_sha256'],
        phase='P2_READY' if ready else 'P1',status='READY_FOR_DEVICE_WINDOW' if ready else 'INSTALLATION_RETEST_PENDING',
        candidate=dict(name='daily-r1-20261209',source_files=len(manifest),source_manifest_sha256=sha(candidate/'source-manifest.json'),
            wheel_sha256=sha(next(candidate.glob('*.whl'))),input_archive_sha256=sha(candidate/'input.tar.gz'),
            local_product_drift=drift),window=None,
        tests=dict(cpu={k:cpu[k] for k in ('status','tests','failures','errors','skipped','seconds')},
            cpu_receipt_sha256=sha(candidate/'cpu.json'),installed=installed),
        steps=[dict(id='P1',status='INSTALLATION_VERIFIED' if ready else 'CPU_PASSED_INSTALLATION_FIXTURES_MISSING'),
            dict(id='P2',status='READY' if ready else 'WAITING_P1',windows_started=0),
            dict(id='P3',status='OFFLINE_PROTOTYPE_TESTED',historical_equivalence=p3['equivalence']['status'],
                public_names=p3['equivalence']['public_names'],rank_recipe_rows=len(p3['equivalence']['rows']),
                native_missing_declarations=sum(r['missing_live_target_declaration'] for r in p3['equivalence']['rows']),
                source='p3-offline-rule-candidates-20261209.json',source_sha256=sha(DOCS/'p3-offline-rule-candidates-20261209.json'),
                product_integrated=False,device_confirmation=False),dict(id='P4',status='PENDING')],
        next_action='Start authorized P2 window' if ready else 'Await explicit fixture transfer approval, rerun both installed-image suites',
        upload_approval=dict(status='PENDING_USER_REPLY' if not ready else 'RETEST_RECEIPTS_PRESENT',
            files=69,archive_sha256=sha(candidate/'test-fixtures.tar.gz'),
            destination='/home/dcat-q38-full-20261201/daily-r1-20261209-daily-install-r2/',
            reason='Automatic approval review rejected new fixture upload; no transfer attempted after rejection'),
        tags=False,LATEST_changed=False,L3_granted=False)
    assert not drift,drift
    (DOCS/'daily-capability-state-20261209.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=state['status'],cpu=state['tests']['cpu'],installed=installed,product_drift=drift),ensure_ascii=False))


if __name__=='__main__':
    main()
