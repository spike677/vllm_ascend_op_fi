"""Bind existing row reviewers to immutable unified-job and isolation evidence."""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_bytes())


def require(ok, code):
    if not ok:
        raise ValueError(code)


def job_identity(job, manifest, window):
    job, manifest, window = map(Path, (job, manifest, window))
    report = load(job / 'evidence/report.json')
    end = load(job / 'exit.json')
    run = load(window)
    controller = run.get('controller') or {}
    require(controller.get('isolation_removed') is True, 'ISOLATION_STILL_ACTIVE')
    require([r.get('event') for r in run.get('isolation', [])].count('start') == 1
            and run['isolation'][-1].get('event') == 'end', 'ISOLATION_END_EVIDENCE_REQUIRED')
    expected = run['root'].rstrip('/') + '/' + job.name
    records = [r for r in controller.get('results', []) if r.get('job') == expected]
    require(len(records) == 1 and records[0].get('exit_code') == 0
            and end.get('exit_code') == 0, 'JOB_DID_NOT_COMPLETE')
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    preflight = load(job / 'evidence/no-model-preflight.json')
    require(preflight.get('status') == 'PASSED'
            and preflight.get('checks', {}).get('source', {}).get('sha256') == manifest_sha,
            'PREFLIGHT_SOURCE_MISMATCH')
    reports = list(report['reports'].values()) if 'reports' in report else [report]
    # Legacy missing-rank probe has no manifest field; its immutable job.env
    # and actual preflight provide the source link. Do not invent a report field.
    source_recorded = job.name != 'missing_rank38_native'
    if source_recorded:
        require(bool(reports) and all(r.get('source_manifest_sha256') == manifest_sha for r in reports),
                'REPORT_SOURCE_MISMATCH')
    # job.env ties the actual invocation to the launcher receipt; it is never rewritten.
    require(hashlib.sha256((job / 'job.env').read_bytes()).hexdigest() == end.get('job_env_sha256'),
            'JOB_ENV_CHANGED')
    return report, dict(source_manifest_sha256=manifest_sha, report_records_source=source_recorded,
        report_sha256=hashlib.sha256((job / 'evidence/report.json').read_bytes()).hexdigest(),
        exit_sha256=hashlib.sha256((job / 'exit.json').read_bytes()).hexdigest(),
        isolation_record_sha256=hashlib.sha256(window.read_bytes()).hexdigest(),
        ended_utc=controller.get('ended_utc'), isolation_removed=True)


def review(job, manifest, window, *, negative=None):
    job = Path(job)
    data, identity = job_identity(job, manifest, window)
    if job.name in ('public_query28', 'public_rope6'):
        from review_product import review_report
        result = review_report(data)
    elif job.name in ('kv14', 'kv40'):
        from review_kv import review_suite
        result = review_suite(job)
        require(result.get('status') == 'PASSED', 'KV_SUITE_REVIEW_FAILED:' + str(result))
    elif job.name == 'collective38_native':
        require(negative is not None, 'MISSING_RANK_NEGATIVE_REQUIRED')
        job_identity(negative, manifest, window)
        from review_native import review_native
        result = review_native(job, Path(negative))
        require(result.get('status') == 'PASSED', 'NATIVE_REVIEW_FAILED:' + str(result.get('issues')))
    else:
        raise ValueError('INTEGRATED_ROW_REVIEW_UNSUPPORTED')
    return dict(status='DEVELOPMENT_INTEGRATED_ROW_REVIEW_PASSED', job=job.name,
                identity=identity, semantic_review=result, qualification_granted=False,
                final_identity_verified=False, remaining=['P4_FINAL_IDENTITY', 'P2_L3_DCAT_USER_PATH'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job', type=Path)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--window', type=Path, required=True)
    parser.add_argument('--negative', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.job, args.manifest, args.window, negative=args.negative)
    result['reviewer_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.output.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], job=result['job'])))
