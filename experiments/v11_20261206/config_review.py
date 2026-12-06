"""Independent review of the six configuration-only runs; preserve originals."""
import hashlib
import json
from pathlib import Path
import re
import sys


def review(root):
    root = Path(root)
    state = json.loads((root / 'state.json').read_bytes())
    if state['status'] != 'COLLECTED_REVIEW_REQUIRED' or not state['isolation_removed']:
        raise ValueError('CONFIGURATION_WINDOW_NOT_CLOSED')
    manifest = json.loads((root / 'SHA256SUMS.json').read_bytes())
    for name, sha in manifest.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
            raise ValueError('ORIGINAL_CHANGED:' + name)
    stages = json.loads((root / 'results.json').read_bytes())
    baseline = stages['baseline']['requests']
    if len(baseline) != 16 or any(r['http'] != 200 for r in baseline):
        raise ValueError('BASELINE_INCOMPLETE')
    comparisons = {}
    for stage in ('rope-fault', 'rope-restored', 'cp-restored'):
        rows = stages[stage]['requests']
        if len(rows) != 16:
            raise ValueError('REQUESTS_INCOMPLETE:' + stage)
        result = []
        for a, b in zip(baseline, rows):
            if a['name'] != b['name']:
                raise ValueError('REQUEST_ORDER_CHANGED')
            original = (root / 'baseline' / a['name']).read_bytes()
            if original != (root / stage / a['name']).read_bytes():
                raise ValueError('REQUEST_CHANGED:' + stage + '/' + a['name'])
            def texts(row):
                return [(c['index'], c.get('text')) for c in row['choices']]
            result.append(dict(request=a['name'], http=b['http'],
                               choices_equal=a['choices'] == b['choices'],
                               text_changed=texts(a) != texts(b),
                               baseline_text=texts(a), actual_text=texts(b)))
        comparisons[stage] = result
    restored = all(r['http'] == 200 and r['choices_equal']
                   for stage in ('rope-restored', 'cp-restored') for r in comparisons[stage])
    refusals = {}
    for stage in ('pcp2', 'dcp2'):
        result = stages[stage]
        log = (root / stage / 'server.log').read_text(errors='replace')
        lines = [line for line in log.splitlines()
                 if re.search(r'(Error:|AssertionError|not supported|must be|divisible|ValidationError)', line)]
        refusals[stage] = dict(classification=result['classification'],
                              ready=result['ready'], exit_code=result.get('exit_code'),
                              error_lines=lines[-20:])
    rope_effect = any(r['text_changed'] for r in comparisons['rope-fault'])
    cp_rejected = all(r['classification'] == 'STARTUP_FAILURE' and r['exit_code'] not in (None, 0)
                      and r['error_lines'] for r in refusals.values())
    return dict(status='PASSED' if restored and rope_effect and cp_rejected else 'REVIEW_REQUIRED',
                row1=dict(classification='EFFECT_DEVIATION' if rope_effect else 'NO_TEXT_EFFECT',
                          changed=sum(r['text_changed'] for r in comparisons['rope-fault']),
                          requests=16, field='text_config.rope_parameters',
                          recovery='ORIGINAL_CONFIGURATION_RESTART'),
                row8=refusals, restored_choices_exact=restored, comparisons=comparisons,
                product_modified=False, qualification_granted=False,
                source_manifest_sha256=state['source_manifest_sha256'],
                original_config_sha256=state['original_config_sha256'],
                isolation_removed=True, originals_manifest_sha256=hashlib.sha256((root/'SHA256SUMS.json').read_bytes()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(review(sys.argv[1]), ensure_ascii=False, indent=2))
