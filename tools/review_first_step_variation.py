"""Offline first-step comparison; no tolerance-based pass or causal attribution."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def decode(data, dtype, shape):
    if dtype == 'torch.bfloat16':
        values = (np.frombuffer(data, dtype='<u2').astype('<u4') << 16).view('<f4')
    elif dtype in ('torch.float16', 'torch.float32'):
        values = np.frombuffer(data, dtype='<f2' if dtype == 'torch.float16' else '<f4')
    else:
        raise ValueError('UNSUPPORTED_DTYPE')
    if values.size != int(np.prod(shape)):
        raise ValueError('SHAPE_BYTES_MISMATCH')
    return values.reshape(shape).astype(np.float64)


def compare(root, left, right, rank):
    requests = [json.loads((root / (label+'-request.json')).read_bytes()) for label in (left, right)]
    for request in requests:
        request.pop('request_id', None)
    assert requests[0] == requests[1], 'REQUEST_MISMATCH'
    responses = [json.loads((root / (label+'-response.json')).read_bytes()) for label in (left, right)]
    prompts = [r['choices'][0]['prompt_token_ids'] for r in responses]
    assert prompts[0] and prompts[0] == prompts[1], 'PROMPT_TOKEN_MISMATCH'
    values = []; blobs = []; metas = []
    for label in (left, right):
        directory = root/'logits'/label/('rank'+str(rank))
        manifest = json.loads((directory/'manifest.json').read_bytes())
        assert manifest['rank'] == rank and manifest['removed'] and not manifest['errors']
        event = manifest['events'][0]
        assert event['call'] == 0 and event['rows']['status'] == 'OBSERVED'
        assert event['shape'][0] == 1 and len(event['rows']['request_ids']) == 1
        spans = list(event['rows']['token_row_ranges'].values())
        assert spans == [[0, len(prompts[0])]], 'PREFILL_ROWS_MISMATCH'
        data = (directory/event['file']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == event['sha256'], 'LOGITS_SHA_MISMATCH'
        blobs.append(data); metas.append(event)
        values.append(decode(data, event['dtype'], event['shape']))
    assert metas[0]['shape'] == metas[1]['shape'] and metas[0]['dtype'] == metas[1]['dtype']
    finite = np.isfinite(values[0]) & np.isfinite(values[1])
    delta = np.abs(values[0][finite] - values[1][finite])
    return dict(labels=[left, right], rank=rank, prompt_tokens=len(prompts[0]),
        logits_sha256=[e['sha256'] for e in metas], byte_equal=blobs[0] == blobs[1],
        elements=int(values[0].size), differing_finite_elements=int(np.count_nonzero(delta)),
        nonfinite_elements=int(np.count_nonzero(~finite)),
        max_abs_difference=float(delta.max()) if delta.size else None,
        mean_abs_difference=float(delta.mean()) if delta.size else None,
        argmax_equal=bool(np.argmax(values[0]) == np.argmax(values[1])) if finite.all() else None,
        first_output_token_equal=responses[0]['choices'][0]['token_ids'][:1] == responses[1]['choices'][0]['token_ids'][:1])


def review(root):
    root = Path(root)
    original = json.loads((root/'SHA256SUMS.json').read_bytes())
    for name, sha in original.items():
        path = (root/name).resolve()
        assert path.is_relative_to(root.resolve()), 'INVALID_ORIGINAL_PATH'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, ('ORIGINAL_CHANGED', name)
    pairs = [('pass1', 'pass2'), ('pass2', 'pass3'), ('pass1', 'pass3')]
    baseline = [compare(root, f'{a}-{i:02d}', f'{b}-{i:02d}', rank)
                for a,b in pairs for i in range(16) for rank in (0,1)]
    post = [compare(root, 'pass2-00', 'post-survey-00', rank) for rank in (0,1)]
    return dict(status='BASELINE_VARIATION_CONFIRMED' if any(not r['byte_equal'] for r in baseline) else 'BASELINE_FIRST_STEP_EXACT',
        original_files=len(original), originals_manifest_sha256=hashlib.sha256((root/'SHA256SUMS.json').read_bytes()).hexdigest(),
        first_step_comparisons=len(baseline), differing_first_steps=sum(not r['byte_equal'] for r in baseline),
        baseline=baseline, post_capture=post, observer_effect='UNRESOLVED', qualification_granted=False,
        limits=['Only first prefill output compared: later generated prefixes may differ.',
                'Baseline still includes existing logits/engine tracing; it is not instrumentation-free.',
                'No full-logits trace during three-channel capture; before/after cannot isolate its active effect.',
                'Magnitude statistics do not relax exact restoration requirements.'])


if __name__ == '__main__':
    result = review(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('baseline','post_capture')}))
