#!/usr/bin/env python3
"""Compare saved baseline/restored responses; does not call a service."""
import argparse
import json
from pathlib import Path

def normalized(payload):
    if payload.get('status') == 'NONFINITE_RESULT' or payload.get('error'):
        raise ValueError('Baseline/restored response is not a normal response')
    choices = payload.get('choices')
    if not isinstance(choices, list) or not choices:
        raise ValueError('Missing nonempty choices')
    result = []
    seen = set()
    for c in choices:
        index = c['index']
        if type(index) is not int or index in seen:
            raise ValueError('Invalid or duplicate choice index')
        seen.add(index)
        text = c.get('text', c.get('message', {}).get('content'))
        if not isinstance(text, str) or not c.get('finish_reason'):
            raise ValueError('Missing text or finish_reason')
        result.append((index, text, c.get('finish_reason'), c.get('token_ids')))
    return sorted(result)

def compare(root):
    root = Path(root)
    results = []
    for tokens in (4, 8):
        a = json.loads((root / f'baseline-{tokens}.json').read_text('utf8'))
        b = json.loads((root / f'restored-{tokens}.json').read_text('utf8'))
        before, after = normalized(a), normalized(b)
        results.append(dict(tokens=tokens, choices=len(before), equal=before == after))
    return dict(status='PASSED' if all(x['equal'] for x in results) else 'FAILED', results=results,
                scope='text, finish_reason and returned token_ids; not full logits')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output_dir')
    args = p.parse_args()
    try:
        result = compare(args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = dict(status='FAILED', reason=str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['status'] == 'PASSED' else 1)
