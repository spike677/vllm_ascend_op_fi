"""Review the closed r4 direct-HTTP control without granting concurrency scope."""
import argparse
import hashlib
import json
from pathlib import Path


def review(root):
    root = Path(root)
    collection = json.loads((root / 'collection.json').read_bytes())
    for name, item in collection['files'].items():
        data = (root / 'replay' / name).read_bytes()
        assert len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256'], name
    row = root / 'replay/row-18-18_api_half'
    run = json.loads((row / 'run.json').read_bytes())
    clean = json.loads((row / 'clean.json').read_bytes())
    query = json.loads((row / 'query.json').read_bytes())
    summary = json.loads((root / 'replay/summary.json').read_bytes())
    assert summary['isolation_removed'] is True
    assert run['status'] == 'OBSERVED_AWAIT_REVIEW' and run['client_requests_overlapped'] is True
    assert all(c['returncode'] == 0 and c['error'] is None for c in run['commands'])
    replies = []
    for index in range(2):
        body, code = (row / f'request-{index}.stdout').read_text().rsplit('\nHTTP=', 1)
        assert code.strip() == '200'
        body = json.loads(body)
        assert body['id'] == f'cmpl-r4-concurrent-{index}' and len(body['choices']) == 1
        replies.append(dict(id=body['id'], completion_tokens=body['usage']['completion_tokens']))
    assert all(clean['recovery']['recovery'][key] is True
               for key in ('bytes_restored', 'resources_zero', 'canary_exact', 'restored'))
    ranks = clean['audit']['ranks']
    assert sorted(r['rank'] for r in ranks) == [0, 1]
    assert all(r[k] == 0 for r in ranks for k in ('leases', 'owners', 'bindings', 'wrappers'))
    counters = clean['recovery']['ranks']
    assert sorted(r['rank'] for r in counters) == [0, 1]
    assert all(r['counters']['failed'] == 0 and r['counters']['consumed'] > 0
               and r['counters']['restored'] == r['counters']['applied'] for r in counters)
    removed = json.loads((root / 'container-removal.json').read_bytes())
    assert removed['removed'] is True and removed['external_data_removed'] is False
    return dict(status='REVIEWED', combination='A2 / 0.26 / Qwen3.8 / TP2',
        source_commit=summary['job']['source_commit'], originals_sha256=collection['archive_sha256'],
        replies=replies, rank_counters=counters, clean=clean['recovery']['recovery'], audit=ranks,
        client_overlap=True, worker_multi_request_frame_proven=False,
        limitation='max_num_seqs=1; overlapping HTTP clients can be queued by vLLM',
        live_query_counts_complete=query['result']['counts']['complete'],
        live_query_gap='Direct HTTP requests appear in clean evidence, but live query has not pulled Worker receipts',
        isolation_removed=True, container_removed=removed['removed'], qualification_changed=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--originals', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = review(args.originals)
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'originals_sha256', 'live_query_counts_complete')}))
