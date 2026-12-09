"""Reconcile B CPU receipts; do not turn missing device checks into passes."""
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs/v1.1-20261206/entry-audit-20261207'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main(revision):
    candidate=ROOT/'.codex-tmp/contracts-candidates'/revision
    cpu=json.loads((candidate/'cpu.json').read_bytes())
    completed=json.loads((candidate/'no-device-qwen4/check.json').read_bytes())
    assert cpu['status']=='PASSED' and cpu['skipped']==4
    assert completed['status']=='PASSED' and completed['tests']==4 and completed['skipped']==0
    assert completed['runner_source']['status']=='SOURCE_PROVEN'
    originals={}
    checks=[]
    for rev in ('b-cpu-r1-20261209',revision):
        base=candidate.parent/rev
        for image in ('qwen4','026'):
            directory=base/('no-device-'+image)
            hashes=json.loads((directory/'SHA256SUMS.json').read_bytes())
            for name,digest in hashes.items():
                assert sha(directory/name)==digest,(rev,image,name)
                originals[str((directory/name).relative_to(ROOT)).replace('\\','/')]=digest
            isolation=json.loads((directory/'isolation.json').read_bytes())
            assert not isolation['devices'] and isolation['network']=='none' and not isolation['running']
            checks.append(dict(revision=rev,image=image,**json.loads((directory/'result.json').read_bytes()),
                               isolation=isolation,raw_manifest_sha256=sha(directory/'SHA256SUMS.json')))
    source_path=candidate/'026-source-sha.json'
    source_check=json.loads(source_path.read_bytes())
    assert source_check['sha256']=='4699af75ac8b4b55283d55190365e93d13820a05888bfa65aea8746deabc4d3a'
    source_check['reviewed_original_matches']=True
    originals[str(source_path.relative_to(ROOT)).replace('\\','/')]=sha(source_path)
    proof=json.loads((DOCS/'b-product-byte-review-20261209.json').read_bytes())
    assert proof['candidate']==revision
    report=dict(status='CPU_SCOPE_COMPLETE_HARDWARE_APPROVAL_REQUIRED',candidate=revision,
        updated_at=datetime.now(timezone.utc).isoformat(),local=dict(total=cpu['tests'],passed=cpu['tests']-cpu['skipped'],
        skipped=cpu['skipped'],failures=cpu['failures'],errors=cpu['errors'],seconds=cpu['seconds']),
        skipped_tests_completed_in_qwen4_image=4,unique_test_coverage=cpu['tests'],
        same_environment_full_suite_claim=False,runner_component_tests=22,
        candidate_identity=proof['candidate_identity'],originals=originals,no_device_checks=checks,
        qwen4_installed_modules=len(completed['installed']),qwen4_runner_source=completed['runner_source'],
        stored_runner_original=source_check,
        unresolved=[dict(check='026 live Worker function object import',status='NOT_VERIFIED_NO_DEVICE',
            first_error='r1 direct runner import: DeviceOperator circular ImportError',
            second_error='r2 official Worker import: native std::logic_error basic_string::_S_construct null not valid, exit 134',
            action='Preserve both originals; verify real Worker in separately approved device window; no upstream patch or guard bypass.')],
        npu_verified=False,qualification_granted=False,tags_changed=False,latest_changed=False)
    save(DOCS/'b-cpu-results-20261209.json',cpu)
    save(DOCS/'b-installed-cpu-review-20261209.json',report)
    # Preserve the two Windows sandbox attempts as diagnostics, not failed
    # product tests: local socket creation stalled before async test execution.
    logs=ROOT/'.codex-tmp/b-cpu-20261209'
    save(logs/'sandbox-attempt-sha.json',{p.name:sha(p) for p in logs.glob('*') if p.is_file() and p.name in
         ('cpu.log','cpu-r2.log','cpu-r2-stacks.txt','cpu-first-run-process.json')})
    index=json.loads((DOCS/'current-evidence-index.json').read_bytes())
    reports={'B_CPU':'b-installed-cpu-review-20261209.json','B_bytes':'b-product-byte-review-20261209.json',
             'C_offline':'b-role-equivalence-20261209.json','F':'b-change-impact-20261209.json'}
    for phase,name in reports.items():
        index['sources'][name]=sha(DOCS/name)
        index['phase_reports'][phase]=name
    index['directives']['B']='CPU_SCOPE_COMPLETE_V3_APPROVAL_REQUIRED_026_LIVE_IMPORT_UNVERIFIED'
    index['directives']['F']='CPU_COMPLETE_65_AFFECTED_61_HISTORICALLY_RUNNABLE'
    save(DOCS/'current-evidence-index.json',index)
    print(json.dumps(dict(status=report['status'],coverage=report['unique_test_coverage'],installed=report['qwen4_installed_modules'])))


if __name__=='__main__':main(sys.argv[1])
