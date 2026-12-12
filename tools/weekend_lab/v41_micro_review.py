"""Review the A2 V4.1 mock service. Never infer real-weight correctness."""
import json
import re
from pathlib import Path
from v41_micro import BASE, P, sha, identity, projected


def review(attempt):
    folder = BASE / ('dcat-blue-v41-1212-micro-' + attempt)
    manifest = (folder / 'SHA256SUMS.json').read_bytes()
    sums = json.loads(manifest)
    for name, digest in sums.items():
        assert Path(name).name == name and sha((folder / name).read_bytes()) == digest

    def raw(name):
        assert name in sums
        return (folder / name).read_bytes()

    def doc(stem):
        return json.loads(raw(stem + '.json'))

    assert doc('state')['closed'] and doc('state')['elapsed'] <= 7200
    plan = json.loads((P / f'v41-micro-{attempt}-plan.json').read_bytes())
    assert plan == doc('projection') and plan['image'] == identity('v1b')['config_id']
    for name, data in projected()[0].items():
        assert raw(name) == data
    for name, digest in doc('input').items():
        assert sums[name] == digest
    for period in ('before', 'after'):
        for card in (2, 5):
            assert f'No running processes found in NPU {card}'.encode() in raw(period + '.txt')
    cmd = doc('launch')
    assert plan['image'] in cmd and '--worker-extension-cls' not in cmd
    assert b'VLLM_USE_V2_MODEL_RUNNER=0' in raw('launch.sh')
    assert '--enable-expert-parallel' in cmd
    for key, expected in [('load-format', 'dummy'), ('tensor-parallel-size', '2'),
                          ('max-num-batched-tokens', '2048'), ('max-model-len', '2048'),
                          ('gpu-memory-utilization', '0.87' if attempt == 'r1' else '0.64')]:
        assert cmd[cmd.index('--' + key)+1] == expected
    log = raw('server.log').decode(errors='replace')
    weights = re.findall(r'Worker_TP(\d)_EP(\d).*Loading model weights took ([\d.]+) GB', log)
    assert sorted((t,e) for t,e,w in weights) == [('0','0'), ('1','1')]
    pool = re.search(r'Available KV cache memory: ([\d.]+) GiB', log)
    assert doc('models')['data'][0]['id'] == 'micro41'
    results = []
    for n in (64, 1184):
        req = doc(f'request-{n}')
        assert req['prompt'] == [30+i%170 for i in range(n)] and req['max_tokens'] == 4
        if attempt == 'r1' and n == 1184:
            assert doc('state')['phase'] == 'FAILED' and 'failure.txt' in sums
            assert 'replay_cache_blocks' in log and 'dsa_v41.py", line 712' in log
            assert 'Tried to allocate 4.29 GiB' in log and '3.60 GiB free' in log
            results.append(dict(prompt_tokens=n, result='SWA_REPLAY_OOM'))
            continue
        out = doc(f'response-{n}')
        c, = out['choices']
        assert c['index'] == 0 and c['finish_reason'] == 'length'
        assert c['prompt_token_ids'] == req['prompt'] and len(c['token_ids']) == 4
        assert all(type(t) is int and 0 <= t < doc('config')['text_config']['vocab_size'] for t in c['token_ids'])
        assert [out['usage'][k] for k in ('prompt_tokens','completion_tokens','total_tokens')] == [n,4,n+4]
        results.append(dict(prompt_tokens=n, result='TOKEN_COUNTS_AND_INPUT_MATCH', ids=c['token_ids']))
    if attempt == 'r2':
        assert doc('state')['phase'] == 'FINISHED' and 'failure.txt' not in sums
        assert 'NPU out of memory' not in log and raw('live-memory.txt')
    calls = re.findall(r'(?:GET /health|POST /v1/completions) HTTP/1.1" 200 OK', log)
    assert calls == ['GET /health HTTP/1.1" 200 OK'] + ['POST /v1/completions HTTP/1.1" 200 OK','GET /health HTTP/1.1" 200 OK'] * (1 if attempt == 'r1' else 2)
    return dict(attempt=attempt, controller=doc('state'), manifest_sha256=sha(manifest),
                verified_files=len(sums), workers_tp_ep_weights_gb=weights,
                pool_gib=float(pool[1]), requests=results, cards_released=True,
                checksums=doc('input')), cmd


if __name__ == '__main__':
    assert __debug__
    first, one = review('r1')
    second, two = review('r2')
    assert [s.replace('micro-r1','micro-r2') if 'micro-r1' in s else
            {'19675':'19676','0.87':'0.64'}.get(s,s) for s in one] == two
    assert all(first['checksums'][k] == second['checksums'][k]
               for k in ('launch.sh','config.json','quant_model_description.json','run_window.py'))
    record = dict(schema='dcat.v41.micro.review.v1', first=first, retry=second,
                  qualification_granted=False, real_model_calibrated=False)
    (P / 'v41-micro-review.json').write_bytes((json.dumps(record, indent=2)+'\n').encode())
    print(first['requests'], second['requests'], second['pool_gib'])
