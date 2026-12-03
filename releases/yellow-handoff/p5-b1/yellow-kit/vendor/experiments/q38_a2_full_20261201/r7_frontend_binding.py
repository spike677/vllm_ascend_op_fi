"""Bind verified R7 frontend records to the exact authority tested on Workers.

This offline tool does not recompile, replace or grant runtime authority.  The
authority file is copied verbatim; observed per-rank tokens join final evidence
to the reviewed transition that was installed before the NPU windows.
"""
import argparse
import copy
import json
from pathlib import Path

from acceptance_bundle import archive
from dcatpfi_tools.records import digest, export_cfe, load, sha_file, verify_l3, verify_evidence
from review_r7_window import formal_audits
from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
from demoncat.runtime.vllm_ascend.worker_extension.persistent_cli_capabilities import NAMES


def capability_ranks_proven(record, scalar, caps):
    expected = record['expected_ranks']
    if not isinstance(caps, list) or len(caps) != len(expected):
        return False
    if all('rank' in c for c in caps):
        return sorted(c['rank'] for c in caps) == expected
    # Frozen PersistentProductClient.capabilities matches every broadcast reply
    # by full Worker identity before returning one capability per self.members.
    # Its public dict has no rank field. Preserve this distinction in the view;
    # do not manufacture rank fields in the original capability records.
    if (record['mechanism'] not in NAMES or any('rank' in c for c in caps)
            or any(c.get('external_provider', {}).get('region_kind') not in
                   ('persistent_weight', 'persistent_kv') for c in caps)):
        return False
    members = scalar.get('worker_identity', [])
    return (sorted(m.get('rank', -1) for m in members) == expected
            and sorted(w.get('rank', -1) for w in scalar.get('workers', [])) == expected
            and all(m.get('worker_start_identity') and m.get('process_start_identity') for m in members)
            and len({m['worker_start_identity'] for m in members}) == len(expected))


def observed_token(record, scalar, authority, authority_sha):
    name = record['mechanism']
    rows = [r for r in authority['records'] if r['l3']['mechanism'] == name]
    if len(rows) != 1:
        raise ValueError('R7_AUTHORITY_MECHANISM_REQUIRED')
    expected = digest(dict(registry=authority_sha, l3=rows[0]['l3']['registration_sha256']))
    caps = scalar.get('product_capabilities', [])
    if (not capability_ranks_proven(record, scalar, caps)
            or scalar.get('implementation_sha256') != record['implementation_sha256']
            or scalar.get('mechanism') != name
            or any(c.get('mechanism') != name or c.get('mode') != 'PRODUCT_REGISTERED'
                   or c.get('product_qualified') is not True
                   or c.get('registration_sha256') != record['deployment_sha256']
                   or c.get('admission_record_sha256') != expected for c in caps)):
        raise ValueError('R7_OBSERVED_FORMAL_CAPABILITY_MISMATCH')
    if not caps[0].get('range') or any(c.get('range') != caps[0]['range'] for c in caps):
        raise ValueError('R7_ALL_RANK_SERVICE_RANGE_REQUIRED')
    return expected, copy.deepcopy(caps[0]['range'])


def checked(base, ref):
    path = Path(base) / ref['path']
    if sha_file(path) != ref['sha256']:
        raise ValueError('R7_BINDING_ORIGINAL_SHA_MISMATCH')
    return load(path)


def bind(registration, authority_path, reviews, metadata, output):
    registration, authority_path, output = map(Path, (registration, authority_path, output))
    if output.exists():
        raise ValueError('NEW_R7_FRONTEND_DIRECTORY_REQUIRED')
    # Recheck evidence, rather than treating an L3 digest as proof of testing.
    doc = load(registration / 'l3.json')
    verify_l3(doc['records'])
    if len(doc['records']) != 49:
        raise ValueError('ALL_49_R7_RECORDS_REQUIRED')
    authority = validate(load(authority_path))
    authority_sha = sha_file(authority_path)
    if doc['implementation_sha256'] != authority['implementation_sha256']:
        raise ValueError('R7_AUTHORITY_IMPLEMENTATION_MISMATCH')
    reports = {}
    for review_path in map(Path, reviews):
        review = load(review_path)
        if review.get('status') != 'R7_WINDOW_FINAL_CHAINS_VERIFIED':
            raise ValueError('R7_VERIFIED_WINDOW_REQUIRED')
        for item in review['items']:
            name = item['mechanism']
            if name in reports:
                raise ValueError('R7_DUPLICATE_WINDOW_MECHANISM')
            ref = item['original_report']
            if sha_file(ref['path']) != ref['sha256']:
                raise ValueError('R7_REPORT_SHA_MISMATCH')
            report = load(ref['path'])
            if (formal_audits(report) != authority_sha
                    or report.get('implementation_sha256') != doc['implementation_sha256']):
                raise ValueError('R7_REPORT_AUTHORITY_MISMATCH')
            reports[name] = ref
    if set(reports) != {r['mechanism'] for r in doc['records']}:
        raise ValueError('R7_FINAL_WINDOW_SET_MISMATCH')
    prepared = []
    for record in doc['records']:
        verify_evidence(record, registration)
        chain = checked(registration, record['release_chain'])
        scalar = checked(registration, chain['final_cycle'])
        env = checked(registration, chain['final_environment'])
        token, service_range = observed_token(record, scalar, authority, authority_sha)
        row = copy.deepcopy(record)
        row.pop('registration_sha256')
        row.update(admission_record_sha256=token, validated_range=env['range'],
                   service_range_observed=service_range,
                   authority_registry_sha256=authority_sha,
                   formal_execution=dict(status='OBSERVED_ALL_RANK_NO_PERMIT',
                       capabilities=chain['final_cycle'],
                       capability_rank_association=('EXPLICIT_RANK_FIELDS' if all('rank' in c for c in scalar['product_capabilities'])
                           else 'PERSISTENT_HOST_VALIDATED_WORKER_MEMBERS; ORIGINAL_CAPABILITIES_HAVE_NO_RANK_FIELD'),
                       authority_origin='PRIOR_VERIFIED_EVIDENCE_PLUS_REVIEWED_TRANSITION'))
        prepared.append(row)
    output.mkdir(parents=True)
    # Proof objects remain in registration/originals. Frontend metadata is an
    # additional view, not a rewrite of evidence or of the tested authority.
    for row in prepared:
        row['formal_execution']['window_report'] = archive(reports[row['mechanism']]['path'], registration)
        row['registration_sha256'] = digest(row)
    verify_l3(prepared)
    cfe, names = export_cfe(metadata, prepared, 'PRODUCT_REGISTERED')
    if set(names) != set(reports):
        raise ValueError('R7_FRONTEND_CFE_SET_MISMATCH')
    (output / 'formal-registry.json').write_bytes(authority_path.read_bytes())
    (output / 'l3.json').write_text(json.dumps(dict(doc, records=prepared), ensure_ascii=False,
                                              indent=2) + '\n', encoding='utf8', newline='\n')
    (output / 'registered.cfe').write_text(cfe, encoding='utf8', newline='\n')
    result = dict(status='R7_FRONTEND_BOUND_TO_OBSERVED_AUTHORITY', records=len(prepared),
                  implementation_sha256=doc['implementation_sha256'],
                  authority_registry_sha256=authority_sha,
                  proof_objects_base=str(registration),
                  files={n: sha_file(output / n) for n in ('formal-registry.json', 'l3.json', 'registered.cfe')})
    (output / 'binding-review.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf8', newline='\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('registration', 'authority-path', 'metadata', 'output'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--reviews', nargs='+', required=True)
    args = vars(p.parse_args())
    args['metadata'] = load(args['metadata'])['mechanisms']
    print(json.dumps(bind(**args)))
