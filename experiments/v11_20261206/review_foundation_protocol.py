"""Independent review of actual no-injection control-boundary originals."""
import collections
import hashlib
import json
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from dcatpfi_tools.b3_inject_proof import output_fingerprint

from review_contract_foundation import check_zero


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def review(root, source_manifest):
    root = pathlib.Path(root).resolve()
    read = lambda name: json.loads((root / name).read_bytes())
    files = read('SHA256SUMS.json')
    need(set(files) == {p.name for p in root.iterdir() if p.is_file() and p.name != 'SHA256SUMS.json'}, 'FILE_SET')
    for name, sha in files.items():
        p = (root / name).resolve()
        need(p.is_relative_to(root) and hashlib.sha256(p.read_bytes()).hexdigest() == sha, 'FILE_SHA:' + name)
    state = read('state.json')
    need(state['status'] == 'PASSED' and state['window_closed'] and state['isolation_removed'], 'WINDOW_STATE')
    raw = pathlib.Path(source_manifest).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == state['source_manifest_sha256'], 'SOURCE_MANIFEST')
    source = json.loads(raw)
    summary = {}
    for profile in ('text', 'b8', '8k', 'vision'):
        hashes = []
        for phase in ('before', 'after'):
            request = read(profile + '-' + phase + '-request.json')
            reply = read(profile + '-' + phase + '-response.json')
            evidence = read(profile + '-' + phase + '-logits.json')
            need(sorted(r['rank'] for r in evidence) == [0, 1] and all(r['ok'] for r in evidence), 'LOGITS_RANK_SET')
            prefix = ('chatcmpl-' if profile == 'vision' else 'cmpl-') + request['request_id']
            rank_hashes = []
            for row in evidence:
                requests = row['value']['requests']
                need(len(requests) == (8 if profile == 'b8' else 1), 'REQUEST_COUNT')
                need(all(rid == prefix or rid.startswith(prefix + '-') for rid in requests), 'REQUEST_JOIN')
                values = {rid.removeprefix(prefix): steps for rid, steps in requests.items()}
                for steps in values.values():
                    need(0 < len(steps) <= request['max_tokens'], 'LOGITS_STEPS')
                    need(all(s['request_row_join'] is True and len(s.get('logits_sha256', '')) == 64 and
                             not any(s[k] for k in ('nan', 'posinf', 'neginf')) for s in steps), 'FULL_FINITE_LOGITS')
                rank_hashes.append(values)
            need(rank_hashes[0] == rank_hashes[1], 'LOGITS_RANK_DIVERGED')
            normalized = output_fingerprint(reply, evidence, [0,1], request_id=prefix,
                expected_choices=8 if profile == 'b8' else 1)['result']['logits']
            indexed = normalized[0]['requests']
            choices = {c['index']: c for c in reply['choices']}
            need(sum(len(item['steps']) for item in indexed) == reply['usage']['completion_tokens'], 'TOTAL_TOKEN_COUNT')
            need(all(choices[item['index'][0]]['finish_reason'] == 'stop' or (
                choices[item['index'][0]]['finish_reason'] == 'length' and len(item['steps']) == request['max_tokens'])
                for item in indexed), 'FINISH_STEP_COUNT')
            hashes.append(normalized)
            if phase == 'before':
                baseline = reply
            else:
                need(reply['choices'] == baseline['choices'] and reply['usage'] == baseline['usage'], 'RESPONSE_NOT_RESTORED')
            if profile == '8k':
                need(4096 < reply['usage']['prompt_tokens'] <= 8188, 'LONG_INPUT_NOT_ACTUAL')
            if profile == 'vision':
                parts = [p for m in request['messages'] for p in m['content'] if p['type'] == 'image_url']
                need(len(parts) == 1 and parts[0]['image_url']['url'].startswith('data:image/png;base64,'), 'REAL_IMAGE_REQUIRED')
        need(hashes[0] == hashes[1], 'FULL_LOGITS_NOT_RESTORED')
        clean = read(profile + '-clean.json')
        check_zero(clean)
        need(all(r['ok'] and r['value']['standard_clean']['restored'] and
                 r['value']['mutation_recovery_tested'] is False for r in clean), 'IDLE_CLEAN_PROOF')
        if (root / (profile + '-host-check.json')).exists():
            host = read(profile + '-host-check.json')
            need(host['exit_code'] == 0 and host['ingress_drained'] and host['own_pause_resumed'] and
                 not host['scheduler_paused'] and not host['mutation_recovery_tested'], 'HOST_PAUSE_RESUME')
            need(host['clean'] == clean, 'HOST_STANDARD_CLEAN')
            if host['binding_granted']:
                need(host['qualification_granted'] is False, 'BINDING_IS_NOT_QUALIFICATION')
                statement=host['host_statement']
                need(statement['ingress_drained'] and statement['own_pause_resumed'] and
                     statement['mutation_recovery_tested'] is False, 'HOST_ATTESTED_FLOW')
                need(sorted(r['rank'] for r in host['bindings'])==[0,1] and all(r['ok'] for r in host['bindings']), 'BINDING_PEERS')
                for row in host['bindings']:
                    need(row['value']['foundation']['status']=='PASS' and set(row['value']['bindings'])=={'C23','C36','C37','C38'}, 'FOUR_FOUNDATION_BINDINGS')
                    for cid,binding in row['value']['bindings'].items():
                        need(binding['status']=='PASS' and binding['mutation_recovery_tested'] is False and
                             not binding['qualification_granted'], 'BINDING_SCOPE')
                        need(binding['binding_sha256']==fingerprint({k:v for k,v in binding.items() if k!='binding_sha256'}), 'BINDING_SHA')
                        need(binding['evidence']['host_statement_sha256']==fingerprint(statement), 'BINDING_HOST_JOIN')
                        observed=next(r['value'] for r in host['after'] if r['rank']==row['rank'])
                        need(binding['evidence']['observations_sha256']==observed['sha256'], 'BINDING_OBSERVATION_JOIN')
                        need(binding['source_identity_sha256']==fingerprint(observed['installed_source_sha256']), 'BINDING_SOURCE_JOIN')
                        for module,item in read('installed-identity.json')['installed'].items():
                            if module.startswith('fault_injection.b3') or module.startswith('dcatpfi_tools.b3_'):
                                need(observed['installed_source_sha256'][item['path']]==item['sha256'], 'BINDING_INSTALLED_BYTES')
            for name,digest in host['host_source_sha256'].items():
                need(source['dcatpfi_tools/' + name] == digest, 'HOST_SOURCE_IDENTITY')
            for phase in ('before','after'):
                need(sorted(r['rank'] for r in host[phase]) == [0,1] and all(r['ok'] for r in host[phase]), 'HOST_PEER_SET')
                for row in host[phase]:
                    value = row['value']
                    need(value['sha256'] == fingerprint({k:v for k,v in value.items() if k != 'sha256'}), 'HOST_WORKER_RECEIPT_SHA')
        else:
            need(read(profile + '-pause.json')['status'] == 'paused' and read(profile + '-resume.json')['status'] == 'resumed', 'PAUSE_RESUME')
        summary[profile] = dict(requests=8 if profile == 'b8' else 1, max_tokens=4,
            response_and_full_logits_exact=True, mutation_recovery_tested=False)
    rows = read('foundation-after.json')
    need(sorted(r['rank'] for r in rows) == [0, 1] and all(r['ok'] for r in rows), 'FOUNDATION_RANK_SET')
    frames_by_rank = {}
    counts_by_rank = {}
    for row in rows:
        value = row['value']
        need(value['sha256'] == fingerprint({k: v for k, v in value.items() if k != 'sha256'}), 'FOUNDATION_RECEIPT_SHA')
        need(value['complete'] and not value['dropped'] and value['method_identity_current'], 'FRAME_LOG_INCOMPLETE')
        need(all(b['admissible'] for b in value['originals'].values()), 'FOREIGN_ORIGINAL')
        for name, digest in value['source_sha256'].items():
            need(source['fault_injection/b3/' + name] == digest, 'PROTOCOL_SOURCE_IDENTITY')
        frames = {}
        counts = collections.Counter()
        for index, event in enumerate(value['events']):
            need(event['index'] == index and event['rank'] == row['rank'] and event['members'] == [0, 1], 'FRAME_IDENTITY')
            need(event['owner'] is None and event['generation'] == 0 and event['recipe_sha256'] is None, 'UNEXPECTED_FAULT_OWNER')
            counts[event['kind']] += 1
            if event['kind'] == 'execute_begin':
                need(event['sequence'] not in frames and event['scheduled'], 'EMPTY_OR_DUPLICATE_FRAME')
                frames[event['sequence']] = dict(scheduled=event['scheduled'], ended=False)
            if event['kind'] in ('execute_begin', 'execute_end'):
                peers = event['metadata_replies']
                need(sorted(p['rank'] for p in peers) == [0, 1], 'FRAME_PEER_SET')
                need(all(p['sequence'] == event['sequence'] and p['owner'] is None and p['generation'] == 0
                         and p['members'] == [0, 1] and not p['quarantined'] for p in peers), 'FRAME_PEER_STATE')
                if event['kind'] == 'execute_end':
                    need(event['sequence'] in frames and not event['failure'], 'FRAME_END')
                    frames[event['sequence']]['ended'] = True
            if event['kind'] == 'logits_result':
                need(event['sequence'] in frames and event['request_row_join'], 'LOGITS_FRAME_JOIN')
                need(set(event['batch_rows']['request_ids']) == set(frames[event['sequence']]['scheduled']), 'LOGITS_REQUEST_SET')
        need(frames and all(f['ended'] for f in frames.values()), 'UNFINISHED_FRAME')
        need(counts['sample_begin'] == counts['sample_end'] == counts['logits_result'], 'SAMPLER_BOUNDARIES')
        need(counts['idle_clean'] == 4, 'IDLE_CLEAN_COUNT')
        frames_by_rank[row['rank']] = frames
        counts_by_rank[row['rank']] = dict(counts)
    need(frames_by_rank[0] == frames_by_rank[1], 'FRAME_RANK_DIVERGED')
    check_zero(read('audit-final.json'))
    if state['complete_bindings']:
        refused=read('untrusted-pass-refused.json')
        need(len(refused)==2 and all(not r['ok'] and 'FOUNDATION_ALL_RANK_BINDING_REFUSED' in r['code'] for r in refused), 'UNTRUSTED_PASS_NOT_REFUSED')
        final=read('bootstrap-final.json')
        need(all(r['value']['shared_contracts']['bound_contracts']==4 and
                 not any(item['supported'] for item in r['value']['recipes'].values()) for r in final['ranks']), 'NUMERICAL_RECIPES_UNLOCKED_EARLY')
    need(read('readiness.json')['ready'], 'READINESS')
    return dict(status='FOUNDATION_PROTOCOL_A2_REVIEW_PASSED', source_manifest_sha256=state['source_manifest_sha256'],
        evidence_manifest_sha256=hashlib.sha256((root / 'SHA256SUMS.json').read_bytes()).hexdigest(), files=len(files),
        elapsed_seconds=state['elapsed_seconds'], profiles=summary, events_by_rank=counts_by_rank,
        complete_bindings=state['complete_bindings'], qualification_granted=False, fault_enabled=False,
        limitation='Idle owner/generation only; no changed-storage recovery or communication fault qualification',
        window_closed=True, isolation_removed=True)


if __name__ == '__main__':
    result = review(sys.argv[1], sys.argv[2])
    pathlib.Path(sys.argv[3]).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))
