"""Collect and independently check the completed large-service CLI smoke."""
import argparse
import io
import json
import subprocess
import tarfile
from pathlib import Path

from dcatpfi_tools.records import digest, load, sha_file
from dcat_smoke import validate_audit


def require(value, code):
    if not value:
        raise ValueError(code)


def check(report, evidence, authority, authority_sha):
    require(report.get('status') == 'FORMAL_LARGE_COMPLETE', 'R7_LARGE_NOT_COMPLETE')
    large = report.get('formal_large', {})
    require(large.get('status') == 'FORMAL_LARGE_TWO_MECHANISMS_PASSED', 'R7_LARGE_RESULT_REQUIRED')
    def audit(rows):
        require(isinstance(rows, list) and sorted(r.get('rank', -1) for r in rows) == [0, 1]
                and all(r.get('mode') == 'PRODUCT_REGISTERED' and r.get('permit_present') is False
                        and r.get('registry_sha256') == authority_sha for r in rows), 'R7_LARGE_NO_PERMIT_REQUIRED')
    audit(report.get('formal_before')); audit(report.get('formal_negatives'))
    for row in report['formal_negatives']:
        require(len(row.get('negatives', [])) == 3 and all(n.get('rejected') is True and
                n.get('code') == 'PRODUCT_COMBINATION_NOT_REGISTERED' for n in row['negatives']), 'R7_LARGE_NEGATIVES_REQUIRED')
    names = ['18.api_half', 'external.row14_int8_token_post']
    require([r.get('mechanism') for r in large.get('results', [])] == names, 'R7_LARGE_TWO_REPRESENTATIVES_REQUIRED')
    observed = []
    for result in large['results']:
        name = result['mechanism']; base = Path(evidence) / ('formal-large-' + name)
        require(result.get('status') == 'PASSED' and result.get('mode') == 'PRODUCT_REGISTERED', 'R7_LARGE_CLI_FAILED')
        audit(result.get('no_permit')); validate_audit(result.get('audit'))
        expected = digest(dict(registry=authority_sha, l3=next(r['l3']['registration_sha256']
                          for r in authority['records'] if r['l3']['mechanism'] == name)))
        caps = result.get('capabilities', [])
        require(len(caps) == 2 and all(c.get('mode') == 'PRODUCT_REGISTERED' and c.get('product_qualified') is True
                and c.get('admission_record_sha256') == expected and c.get('mechanism') == name
                and c.get('range', {}).get('max_context') == 8192 and c['range'].get('max_num_seqs') == 4
                and c['range'].get('max_tokens', 0) > 4 and c.get('warnings') for c in caps), 'R7_LARGE_CAPABILITIES_UNPROVEN')
        commands = result['commands']
        required = ['list fault', 'show ' + name, 'inject external.unregistered_formal_probe',
                    'inject ' + name, 'query ' + name, 'clean ' + name]
        require(all(any(c['command'] == n and c['exit_code'] ==
                       (4 if n == 'inject external.unregistered_formal_probe' else 0)
                       for c in commands) for n in required), 'R7_LARGE_COMMAND_CHAIN_INCOMPLETE')
        for i, command in enumerate(commands):
            stdout, stderr = (base / (str(i) + '-' + suffix + '.txt') for suffix in ('stdout', 'stderr'))
            require(sha_file(stdout) == command['stdout_sha256'] and sha_file(stderr) == command['stderr_sha256'], 'R7_LARGE_COMMAND_BYTES_CHANGED')
            require(command['exit_code'] == command['expected_exit'], 'R7_LARGE_COMMAND_EXIT_MISMATCH')
            if command.get('expected_code'):
                require(command['expected_code'] in stdout.read_text(encoding='utf8'), 'R7_LARGE_REFUSAL_CODE_MISSING')
        require(sum(c.get('expected_code') == 'PRODUCT_SESSION_ALREADY_ACTIVE' and c['exit_code'] == 4 for c in commands) == 2
                and sum(c.get('expected_code') == 'PRODUCT_SESSION_NOT_ACTIVE' and c['exit_code'] == 4 for c in commands) == 2,
                'R7_LARGE_DUPLICATE_NEGATIVES_REQUIRED')
        responses = load(base / 'responses.json')
        baseline = responses['responses']['baseline']['choices']
        require(baseline == responses['responses']['off']['choices'] == responses['responses']['health']['choices'], 'R7_LARGE_RECOVERY_NOT_EXACT')
        require(len(responses['fault']) == 2 and all(r['choices'] != baseline for r in responses['fault']), 'R7_LARGE_EFFECT_MISSING')
        require(all(len(r['choices'][0]['logprobs']['tokens']) == 6 for r in responses['fault']), 'R7_LARGE_SIX_TOKENS_REQUIRED')
        queue = result['queue']; events = queue['events']
        require(queue['maximum'] == 1 and queue['active'] == 0 and len(events) == 4,
                'R7_LARGE_SERIAL_QUEUE_UNPROVEN')
        require([e['stage'] for e in events] == ['entered', 'completed', 'entered', 'completed']
                and events[0]['index'] == events[1]['index'] and events[2]['index'] == events[3]['index']
                and events[0]['index'] != events[2]['index']
                and events[2]['queued'] < events[1]['at'] <= events[2]['at'], 'R7_LARGE_CONCURRENT_SUBMISSION_NOT_QUEUED')
        observed.append(dict(mechanism=name, admission_record_sha256=expected, effect='API_CHOICES_DIFFER',
                             exact_off_health=True, queued_requests=2, generated_tokens=6,
                             response_sha256=sha_file(base / 'responses.json')))
    return dict(status='R7_LARGE_CLI_ORIGINALS_VERIFIED', items=observed, authority_registry_sha256=authority_sha,
                full_logits_claimed=False, scope='8192 context service / max_num_seqs4 / two queued requests / 6 tokens')


def collect(remote_root, authority, output):
    require(remote_root.startswith('/home/dcat-q38-full-20261201/p1-') and remote_root.rsplit('/', 1)[1][3:].isdigit(), 'R7_KNOWN_WINDOW_REQUIRED')
    output = Path(output); require(not output.exists(), 'NEW_R7_LARGE_DIRECTORY_REQUIRED')
    code = '''from pathlib import Path
import sys,io,tarfile,json
r=Path(ROOT);s=json.loads((r/'summary.json').read_bytes())
assert s.get('isolation_removed') is True and all(v['exit_code']==0 for v in s['results'])
e=r/'cross_text/evidence';files=[r/'summary.json',r/'cross_text/job.env']+[p for p in e.rglob('*') if p.is_file()]
assert sum(p.stat().st_size for p in files)<268435456
b=io.BytesIO()
with tarfile.open(fileobj=b,mode='w:gz') as t:
 for p in files:
  assert not p.is_symlink() and p.resolve().is_relative_to(r)
  t.add(p,arcname=p.relative_to(r).as_posix(),recursive=False)
sys.stdout.buffer.write(b.getvalue())
'''.replace('ROOT', repr(remote_root))
    run = subprocess.run(['ssh', 'npu-dual', '/root/miniconda3/bin/python', '-S', '-'], input=code.encode(), capture_output=True)
    if run.returncode:
        raise RuntimeError(run.stderr.decode(errors='replace'))
    output.mkdir(parents=True)
    (output / 'originals.tar.gz').write_bytes(run.stdout)
    with tarfile.open(fileobj=io.BytesIO(run.stdout), mode='r:gz') as archive:
        for member in archive.getmembers():
            target = output / member.name
            require(member.isfile() and target.resolve().is_relative_to(output.resolve()), 'R7_LARGE_ARCHIVE_ESCAPE')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(archive.extractfile(member).read())
    evidence = output / 'cross_text/evidence'
    result = check(load(evidence / 'report.json'), evidence, load(authority), sha_file(authority))
    result.update(remote_root=remote_root, original_archive_sha256=sha_file(output / 'originals.tar.gz'),
                  report_sha256=sha_file(evidence / 'report.json'), window_summary=load(output / 'summary.json'))
    (output / 'review.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf8', newline='\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('remote-root', 'authority', 'output'):
        p.add_argument('--' + key, required=True)
    print(json.dumps(collect(**vars(p.parse_args()))))
