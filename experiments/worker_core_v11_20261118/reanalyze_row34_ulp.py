"""Offline sample-only reanalysis. Never qualifies historical 34 receipts."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

PRECISION = {'torch.bfloat16': (7, -126), 'torch.float16': (10, -14),
             'torch.float32': (23, -126)}


def reference_ulp(value, dtype):
    """Binade spacing at the reference magnitude, clamped for subnormals."""
    if dtype not in PRECISION or not math.isfinite(value):
        raise ValueError('FINITE_SUPPORTED_REFERENCE_REQUIRED')
    bits, emin = PRECISION[dtype]
    exponent = math.frexp(abs(value))[1] - 1 if value else emin
    return math.ldexp(1.0, max(exponent, emin) - bits)


def sample_distribution(samples, dtype):
    histogram = {'0': 0, '(0,1]': 0, '>1': 0, 'nonfinite': 0}
    values = []
    for sample in samples:
        before, after = sample['before'], sample['after']
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (before, after)):
            histogram['nonfinite'] += 1
            values.append(dict(sample, reference_ulp=None, ulp_error=None))
            continue
        unit = reference_ulp(before, dtype)
        ratio = abs(after - before) / unit
        histogram['0' if ratio == 0 else '(0,1]' if ratio <= 1 else '>1'] += 1
        values.append(dict(sample, reference_ulp=unit, ulp_error=ratio))
    return dict(scope='STORED_SAMPLES_ONLY_NOT_FULL_TENSOR', histogram=histogram,
                samples=values, max_ulp=max((x['ulp_error'] for x in values
                                           if x['ulp_error'] is not None), default=None))


def observations(value):
    if isinstance(value, dict):
        if all(k in value for k in ('phase', 'coverage', 'quant_rows_effect', 'output')):
            yield value
        for child in value.values():
            yield from observations(child)
    elif isinstance(value, list):
        for child in value:
            yield from observations(child)


def analyze(case, raw_root, evidence_root):
    source = raw_root / case / 'receipt.json.gz'
    raw = source.read_bytes()
    original = json.loads((evidence_root / case / 'originals.json').read_text())[0]
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == original['sha256'] and len(raw) == original['bytes'], 'ORIGINAL_IDENTITY_MISMATCH'
    doc = json.loads(gzip.decompress(raw))
    assert doc['mechanism'] == '34.shape_splitk_cast' and doc['tp'] == 2
    rows = []
    for scope in doc['scopes']:
        request = next(x for x in scope['requests'] if x['phase'] == 'fault')
        assert sorted(request['result']['ranks']) == ['0', '1']
        for rank, result in request['result']['ranks'].items():
            obs = [x for x in observations(result) if x['phase'] == 'fault']
            unique = {json.dumps({k: x[k] for k in ('coverage', 'output', 'quant_rows_effect')}, sort_keys=True) for x in obs}
            assert len(unique) == 1, 'AMBIGUOUS_FAULT_OBSERVATION'
            for call in obs[0]['quant_rows_effect']['calls']:
                numeric = call['effect']['values']
                samples = numeric['samples']
                assert len(samples) < numeric['elements'], 'REVIEW_FULL_DATA_PATH_SEPARATELY'
                assert numeric['changed_elements'] == call['changed_elements']
                rows.append(dict(owner=scope['owner'], rank=int(rank), site=call['site'],
                    forward=call['forward'], ordinal=call['ordinal'], shape=call['shape'],
                    dtype=numeric['dtype'], elements=numeric['elements'], changed_elements=call['changed_elements'],
                    full_tensor_available=False, pre_output_cast_fp32_values_available=False,
                    full_histogram={'0': numeric['elements'] - call['changed_elements'], '(0,1]': None, '>1': None},
                    sample_analysis=sample_distribution(samples, numeric['dtype']),
                    relative_max_error_recorded=call['relative_max_error'],
                    mean_relative_error=None, fp16_same_inputs_relative_error=None,
                    max_abs_diff_recorded=numeric['max_abs_diff_finite'],
                    argmax_reference_value=None, argmax_after_value=None,
                    unavailable_reason='Only four sampled output pairs and aggregates were recorded; parameter hashes do not reconstruct operands or full outputs. BF16 samples cannot reconstruct pre-cast FP32 values.'))
    old_review = evidence_root / case / 'review.json'
    return dict(case=case, source=str(source.resolve()), remote_original=original['path'],
                receipt_sha256=digest, receipt_bytes=len(raw),
                historical_review_sha256=hashlib.sha256(old_review.read_bytes()).hexdigest(),
                historical_status=json.loads(old_review.read_bytes())['status'],
                full_reanalysis_complete=False, acceptance_granted=False, calls=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--evidence-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = dict(schema='demoncat.row34.ulp_reanalysis.v1',
                  purpose='Historical evidence inventory and sample diagnostics only; prospective confirmation required',
                  gate_definition='abs(actual-reference)/ULP_at_reference_dtype_magnitude <= 1 for every changed finite element',
                  full_reanalysis_complete=False, acceptance_granted=False,
                  cases=[analyze(case, args.raw_root, args.evidence_root) for case in ('e1', 'e4')])
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({r['case']: dict(calls=len(r['calls']), samples=sum(len(x['sample_analysis']['samples']) for x in r['calls']),
        sampled_over_1=sum(x['sample_analysis']['histogram']['>1'] for x in r['calls']), full_reanalysis_complete=False)
        for r in result['cases']}))


if __name__ == '__main__':
    main()
