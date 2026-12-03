"""Derive P5-B records only after all five actual R7 windows pass review."""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path

from dcatpfi_tools.records import load, sha_file, verify_l3
from final_registration import build as register
from r7_frontend_binding import bind, checked
from tools.effect_offline_summary import summarize

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DOCS = REPO / 'docs/worker_core_v1/q38_a2_full_20261201'


def ref(path):
    path = Path(path)
    return dict(path=path.as_posix(), bytes=path.stat().st_size, sha256=sha_file(path))


def save(path, value):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def assemble(state_path, provenance, authority, output):
    state = load(state_path)
    plan = load(DOCS / 'p4-regression-plan.json')
    specs = {r['mechanism']: r for r in plan['entries']}
    if len(specs) != 49:
        raise ValueError('R7_EXPECTED_49_PLAN_REQUIRED')
    required = dict(text36=36, batch=1, rope8k=1, vision=9, communication=2)
    windows = [w for w in state['windows'] if w['name'] in required]
    if len(windows) != 5 or {w['name'] for w in windows} != set(required):
        raise ValueError('R7_FIVE_WINDOWS_REQUIRED')
    reviews, items = [], []
    for window in windows:
        if window.get('status') != 'VERIFIED' or window.get('count') != required[window['name']]:
            raise ValueError('R7_WINDOW_STILL_PENDING:' + window['name'])
        if window['summary'].get('isolation_removed') is not True or any(r['exit_code'] != 0 for r in window['summary']['results']):
            raise ValueError('R7_WINDOW_NOT_CLEANLY_CLOSED')
        review = load(window['review'])
        if review.get('status') != 'R7_WINDOW_FINAL_CHAINS_VERIFIED' or len(review['items']) != required[window['name']]:
            raise ValueError('R7_WINDOW_REVIEW_NOT_PASSED')
        reviews.append(window['review']); items.extend(review['items'])
    if len(items) != 49 or {i['mechanism'] for i in items} != set(specs):
        raise ValueError('R7_FINAL_MECHANISM_SET_MISMATCH')
    proof = load(provenance); impl = proof['implementation_sha256']
    output = Path(output)
    if output.exists():
        raise ValueError('NEW_P5_B_RECORDS_DIRECTORY_REQUIRED')
    output.mkdir(parents=True)
    # The live runner may still be advancing the large smoke. Preserve this
    # exact observation instead of referencing its subsequently mutable state.
    save(output / 'sequence-snapshot.json', state)
    state_ref = ref(output / 'sequence-snapshot.json')
    index = dict(status='ALL_49_R7_ACTUAL_FINAL_CHAINS_VERIFIED', implementation_sha256=impl,
                 sequence_state=state_ref, windows=windows, items=items)
    save(output / 'final-bundle-index.json', index)
    reg = output / 'registration'
    result = register([REPO / i['bundle'] for i in items], impl,
                      load(REPO / 'dcatpfi_tools/metadata.json')['mechanisms'], reg)
    # Preserve the original generated view; the frontend adds only independently
    # checked observed admission-token references, never new runtime authority.
    (reg / 'evidence-l3.json').write_bytes((reg / 'l3.json').read_bytes())
    (reg / 'evidence-registered.cfe').write_bytes((reg / 'registered.cfe').read_bytes())
    result['initial_evidence_view_files'] = {
        'evidence-l3.json': result['files']['l3.json'],
        'evidence-registered.cfe': result['files']['registered.cfe']}
    binding = bind(reg, authority, reviews, load(REPO / 'dcatpfi_tools/metadata.json')['mechanisms'], output / 'frontend')
    for name in ('formal-registry.json', 'l3.json', 'registered.cfe', 'binding-review.json'):
        (reg / name).write_bytes((output / 'frontend' / name).read_bytes())
    result['files'] = {name: sha_file(reg / name) for name in
        ('formal-registry.json', 'l3.json', 'registered.cfe', 'binding-review.json', 'registration-sources.json')}
    formal = load(reg / 'l3.json'); verify_l3(formal['records'])
    rows, effects, coverage = [], [], []
    for record in formal['records']:
        name = record['mechanism']; spec = specs[name]
        chain = checked(reg, record['release_chain'])
        env = checked(reg, chain['final_environment'])
        scalar = checked(reg, chain['final_cycle'])
        acceptance = checked(reg, chain['acceptance_record'])
        consistency = checked(reg, acceptance['consistency'])
        original_scalar = checked(reg, consistency['cycles'][0])
        effect_raw = checked(reg, chain['final_product_effect_raw'])
        coverage.append(dict(mechanism=name, original=chain['final_product_effect_raw'],
            scopes=[dict(owner=s['owner'], index=s['index'],
                         ranks=s['evidence']['ranks']) for s in effect_raw['scopes']],
            interpretation='Original provider counter units retained: persistent transactions are not model-forward counts; changed_elements is separate; changed<applied is permitted; no extra calls for non-owner vocabulary ranks'))
        if env['profile'] != spec['profile']:
            raise ValueError('R7_PROFILE_PLAN_MISMATCH:' + name)
        rows.append(dict(mechanism=name, status='FORMAL_PASS', qualification_granted=True,
            class_id=record['class_id'], profile=env['profile'], deployment_sha256=record['deployment_sha256'],
            final_implementation_sha256=impl, registration_sha256=record['registration_sha256'],
            admission_record_sha256=record['admission_record_sha256'],
            resolved_targets=record['resolved_targets'], resolved_target_count=len(record['resolved_targets']),
            release_chain=record['release_chain'], census=record['census'],
            validated_range=record['validated_range'], service_range_observed=record['service_range_observed'],
            scope='BLUE_A2_026_QWEN38_W8A8_TP2_EAGER_REGISTERED_IDENTITY'))
        effects.append(dict(mechanism=name, status='FORMAL_PASS', effect=summarize(scalar),
            scalar_original=chain['final_cycle'], sampling=scalar.get('sampling'),
            historical_acceptance_effect=summarize(original_scalar),
            historical_acceptance_scalar=consistency['cycles'][0],
            historical_metrics_note='Historical teacher-forced metrics are not new R7 measurements; alias15 fault values need not repeat',
            effect_grade=None, grade_policy='E0_ONLY_NO_E1_E4',
            scope='R7_NEW_PROCESS_NO_PERMIT_CYCLE; historical three-cycle evidence stays in release_chain',
            truncated_answer_accuracy_not_claimed=True))
    counts = dict(Counter(r['status'] for r in rows))
    save(reg / '49-variant-status.json', dict(schema='dcat.q38.final_status.v1', implementation_sha256=impl,
         combination='BLUE_A2_QWEN38_W8A8_026_CANN91_TP2', counts=counts, items=rows))
    save(reg / '49-actual-target-census.json', dict(schema='dcat.q38.final_census.v1', implementation_sha256=impl, items=rows))
    save(reg / '49-effects.json', dict(schema='dcat.q38.final_effects.v1', items=effects,
        limitations=['No E1-E4 grading', 'Truncated answers are not accuracy scores',
                     'Nonfinite metrics retain null and reason', 'Sampling scores are distinct from model logits']))
    save(reg / '49-rank-coverage.json', dict(schema='dcat.q38.final_rank_coverage.v1', items=coverage))
    ledger = copy.deepcopy(load(DOCS / 'v1-ledger-scope-D032.json')); by = {r['mechanism']:r for r in rows}
    for row in ledger['rows']:
        for variant in row['variants']:
            variant.update(current_state=by[variant['mechanism']]['status'], formal_qualification=True,
                           final_variant=by[variant['mechanism']])
        if row['variants']:
            row.update(state='FORMAL_PASS', formal_qualification=True)
    ledger.update(schema='dcat.q38.final_41_row_ledger.v1', implementation_sha256=impl,
                  note='49 variants, not 49 library rows; no qualification added to unmapped rows')
    ledger['historical_scope_sources'] = ledger.pop('sources')
    ledger['sources'] = [ref(DOCS / 'v1-ledger-scope-D032.json'), ref(reg / '49-variant-status.json')]
    ledger['counts'].update(formal_pass=49, closed_variants=0,
                           formal_rows=sum(bool(r.get('formal_qualification')) for r in ledger['rows']))
    save(reg / '41-row-ledger.json', ledger)
    result.update(binding=binding, counts=counts, actual_new_process_runs=49,
                  source=ref(provenance), state=state_ref, large_smoke='SEPARATE_REVIEW_REQUIRED')
    save(output / 'registration-review.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('state-path', 'provenance', 'authority', 'output'):
        p.add_argument('--' + key, required=True)
    print(json.dumps(assemble(**vars(p.parse_args()))))
