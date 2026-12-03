"""Package verified P5-B inputs without rebuilding the tested product."""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

from dcatpfi_tools.records import load, sha_file, verify_l3
from tools.generate_p5b_yellow_review import generate as yellow_review
from verify_p5b_delivery import require, sha

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DOCS = REPO / 'docs/worker_core_v1/q38_a2_full_20261201'


def save(path, value):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def package(records, large, output, archive, delivery_tag):
    records, large, output, archive = map(Path, (records, large, output, archive))
    reg = records / 'registration'
    status = load(reg / '49-variant-status.json')
    review = load(records / 'registration-review.json')
    large_review = load(large / 'review.json')
    require(status.get('counts') == {'FORMAL_PASS': 49}
            and review.get('status') == 'RF_L3_VERIFIED' and review.get('actual_new_process_runs') == 49
            and review.get('binding', {}).get('status') == 'R7_FRONTEND_BOUND_TO_OBSERVED_AUTHORITY', 'P5_B_49_VERIFIED_REQUIRED')
    for name, expected in {**review['files'], **review['initial_evidence_view_files']}.items():
        require(sha(reg / name) == expected, 'P5_B_REGISTRATION_VIEW_SHA_MISMATCH:' + name)
    require(large_review.get('status') == 'R7_LARGE_CLI_ORIGINALS_VERIFIED'
            and large_review['window_summary'].get('isolation_removed') is True
            and all(r['exit_code'] == 0 for r in large_review['window_summary']['results']), 'P5_B_LARGE_CLOSING_REQUIRED')
    l3 = load(reg / 'l3.json'); verify_l3(l3['records'])
    require(len(l3['records']) == 49 and all(r.get('formal_execution', {}).get('status') == 'OBSERVED_ALL_RANK_NO_PERMIT'
            for r in l3['records']), 'P5_B_FORMAL_EXECUTION_REQUIRED')
    authority_sha = sha(reg / 'formal-registry.json')
    require(authority_sha == large_review['authority_registry_sha256'], 'P5_B_LARGE_AUTHORITY_MISMATCH')
    proof = load(HERE / 'release-11d37e51-r7-provenance.json')
    require(status['implementation_sha256'] == proof['implementation_sha256'], 'P5_B_SOURCE_MISMATCH')
    candidate = HERE / 'evidence/release-11d37e51-r7-fix'
    cm = load(candidate / 'candidate-manifest.json')
    require(cm['source_commit'] == proof['source_commit'], 'P5_B_CANDIDATE_SOURCE_MISMATCH')
    require(not output.exists() and not output.with_suffix('.zip').exists() and not archive.exists(), 'NEW_P5_B_OUTPUTS_REQUIRED')
    objects = sorted((reg / 'originals').iterdir())
    require(objects and all(p.is_file() and p.name == sha(p) for p in objects), 'P5_B_ORIGINAL_OBJECT_INVALID')
    output.mkdir(parents=True); archive.parent.mkdir(parents=True, exist_ok=True)

    def cp(src, name):
        dst = output / name
        require(not dst.exists(), 'P5_B_DUPLICATE_TARGET:' + str(name))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        require(sha(src) == sha(dst), 'P5_B_COPY_BYTES_CHANGED')

    # All content-addressed objects in one portable D-drive archive. No new
    # archive repository and no deletion of historical originals.
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
        for path in objects:
            zipped.write(path, 'originals/' + path.name)
    archive_info = dict(filename=archive.name, bytes=archive.stat().st_size,
        sha256=sha(archive), objects=len(objects), unpacked_bytes=sum(p.stat().st_size for p in objects))
    for row in cm['files']:
        source = candidate / row['path']
        require(sha(source) == row['sha256'], 'P5_B_CANDIDATE_BYTES_CHANGED')
        cp(source, Path('candidate') / row['path'])
    for name in ('candidate-manifest.json', 'SHA256SUMS'):
        cp(candidate / name, Path('candidate') / name)
    prepared = load(HERE / 'P5-B-R7-artifacts-preparation.json')
    require(prepared['implementation_sha256'] == proof['implementation_sha256'], 'P5_B_ARTIFACT_IDENTITY_MISMATCH')
    for name, row in prepared['files'].items():
        require(sha(REPO / row['path']) == row['sha256'], 'P5_B_ARTIFACT_BYTES_CHANGED')
        cp(REPO / row['path'], name)
    for path in reg.iterdir():
        if path.is_file():
            cp(path, Path('registration') / path.name)
    for path in records.iterdir():
        if path.is_file():
            cp(path, Path('reports') / path.name)
    reports = ('release-11d37e51-r7-provenance.json', 'install-11d37e51-check.json',
        'cpu-1796270536921369700.json', 'r7-startup-preflight-11d37e51.json',
        'R6-R7-authorization-transition-r2.json', 'R7-semantic-review-index-r2a.json',
        'R7-pilot-11d37e51-review.json', 'P5-B-R7-artifacts-preparation.json',
        'P5-B-delivery-tools-cpu.json')
    for name in reports:
        cp(HERE / name, Path('reports') / name)
    cp(HERE / 'evidence/release-environment-r7-20261203/environment.json', 'environments/candidate.json')
    for path in sorted(large.rglob('*')):
        if path.is_file() and path.name not in ('originals.tar.gz', 'http-server.log', 'process.log'):
            cp(path, Path('large') / path.relative_to(large))
    for name in ('verify_p5b_delivery.py', 'review_r7_large.py', 'dcat_smoke.py',
                 'assemble_r7_records.py', 'r7_frontend_binding.py', 'package_p5b_r7.py'):
        cp(HERE / name, Path('build-tools') / name)
    cp(HERE / 'verify_p5b_delivery.py', 'verify_delivery.py')
    cp(REPO / 'tools/bind_acceptance_frontend.py', 'tools/bind_acceptance_frontend.py')
    cp(REPO / 'tools/check_q38_candidate_install.py', 'tools/check_q38_candidate_install.py')
    cp(REPO / 'tools/generate_p5b_yellow_review.py', 'build-tools/generate_p5b_yellow_review.py')
    for path in DOCS.iterdir():
        if path.is_file() and (path.name.startswith(('v1-', 'r7-', 'P5-B-')) or path.name == 'p4-regression-plan.json'):
            cp(path, Path('docs') / path.name)
    require((DOCS / 'P5-B-one-page-summary.md').is_file(), 'P5_B_CURRENT_README_REQUIRED')
    cp(DOCS / 'P5-B-one-page-summary.md', 'README.md')
    # Retain the valid prior acceptance syntax separately. It is deliberately
    # not relabelled as R7 NPU evidence. Bind live acceptance SHA with the tool
    # before using a new combination; only the formal view is current R7.
    historic = REPO / 'releases/blue-q38-a2-v1-p5-a1-20261203/registration'
    for name in ('acceptance.cfe', 'acceptance-l3.json'):
        cp(historic / name, Path('historical-acceptance-r6') / name)
    yellow_review(reg, output / 'yellow-review')
    files = [dict(path=p.relative_to(output).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(output.rglob('*')) if p.is_file()]
    manifest = dict(schema='dcat.q38.p5b.delivery.v1', status='P5_B_A2_026_FORMAL_FINAL',
        source_commit=proof['source_commit'], implementation_sha256=proof['implementation_sha256'],
        delivery_tag=delivery_tag, counts=status['counts'], mechanisms=sorted(r['mechanism'] for r in l3['records']),
        authority_registry_sha256=authority_sha, files=files, original_archive=archive_info,
        scope='A2 Ascend910B4 / CANN9.1 / vLLM0.26 / Qwen3.8 W8A8 / TP2 eager; actual identities required',
        historical_acceptance='R6 acceptance frontend preserved byte-for-byte for syntax history; not R7 qualification',
        formal_qualification='49 current R7 no-permit cycles joined to original three-cycle acceptance',
        next_wait='Yellow six-command evidence received; B.1 host demonstration and owner screenshots follow; no A3/V4 qualification')
    save(output / 'manifest.json', manifest)
    (output / 'SHA256SUMS').write_text(''.join(r['sha256'] + '  ' + r['path'] + '\n' for r in files)
        + sha(output / 'manifest.json') + '  manifest.json\n', encoding='utf8', newline='\n')
    zip_path = output.with_suffix('.zip')
    with zipfile.ZipFile(zip_path, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
        for path in sorted(output.rglob('*')):
            if path.is_file():
                zipped.write(path, path.relative_to(output).as_posix())
    result = dict(status='P5_B_PACKAGED_PENDING_INDEPENDENT_REVIEW',
        zip=dict(path=str(zip_path), bytes=zip_path.stat().st_size, sha256=sha(zip_path)),
        manifest_sha256=sha(output / 'manifest.json'), original_archive=archive_info,
        authority_registry_sha256=authority_sha, implementation_sha256=proof['implementation_sha256'])
    save(HERE / 'P5-B-package-result.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('records', 'large', 'output', 'archive', 'delivery-tag'):
        p.add_argument('--' + key, required=True)
    print(json.dumps(package(**vars(p.parse_args()))))
