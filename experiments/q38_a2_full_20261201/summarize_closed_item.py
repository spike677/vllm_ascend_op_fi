"""Derived review index; never grants final registration or edits originals."""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_bytes())


def reference(path):
    path = Path(path)
    return dict(path=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def report_item(report, mechanism, directory, mapping):
    """Read dedicated profile reports without manufacturing shared-report rows."""
    if 'mechanisms' in report:
        matches=[i for i in report['mechanisms'] if i['mechanism']==mechanism]
        if len(matches)!=1:raise ValueError('ITEM_NOT_CLOSED_IN_REPORT')
        item=matches[0]
        legacy_alias=(mechanism=='15.alias_detach' and item['status']=='FAILED_SAFE_TO_CONTINUE'
            and item.get('error','').splitlines()[-1:]==['ValueError: ITEM_CLOSING_NOT_PASSED:CYCLE_FINGERPRINT_MISMATCH:hidden_sha256,CYCLE_FINGERPRINT_MISMATCH:logits_sha256'])
        if item['status'] not in ('ITEM_CLOSED','PASSED') and not legacy_alias:
            raise ValueError('ITEM_NOT_CLOSED_IN_REPORT')
        # Only the exact superseded review refusal is accepted here. The caller
        # and final L3 gate independently recheck cycles, recovery and closing.
        return matches[0],None
    if report.get('mechanism')!=mechanism:raise ValueError('ITEM_REPORT_MECHANISM_MISMATCH')
    if mechanism=='quant.batch_shared_scale':
        if report.get('status')!='HTTP_FROZEN_BATCH_THREE_CYCLES_COMPLETE':
            raise ValueError('ITEM_BATCH_NOT_CLOSED')
        from batch_service import validate_single
        validate_single(report['batch_single_negative'])
        entry=mapping['product_batch_canary_negative.json'];path=Path(directory)/entry['local']
        if reference(path)['sha256']!=entry['sha256']:raise ValueError('ITEM_NEGATIVE_SHA_MISMATCH')
        negative=load(path);serial=negative['serial_missing_permit'];reply=serial['missing_permit_cli']
        if (negative.get('mechanism')!=mechanism or negative.get('health_http')!=200
                or negative.get('nonserial_canary',{}).get('exit_code')!=4
                or 'PRODUCT_BATCH_CANARY_REQUIRES_SERIAL_B1' not in negative['nonserial_canary'].get('refusal_codes',[])
                or reply.get('exit_code')!=4
                or reply.get('error_type')!='ProductContractRefused'
                or sorted(r.get('rank',-1) for r in reply.get('refusals',[]))!=[0,1]
                or any(r.get('code')!='ORDINARY_ROUTE_NOT_ACCEPTED_FOR_DEPLOYMENT' for r in reply['refusals'])):
            raise ValueError('ITEM_BATCH_NEGATIVES_NOT_PROVEN')
        for rows in (negative.get('resources',[]),serial.get('audit',[])):
            if (sorted(r.get('rank',-1) for r in rows)!=[0,1]
                    or any(r.get(k)!=0 for r in rows for k in ('leases','owners','bindings','wrappers'))):
                raise ValueError('ITEM_BATCH_NEGATIVE_RESOURCES_NOT_ZERO')
        return dict(missing_permit=reply,negative_audit=serial['audit'],wall_seconds=report.get('wall_seconds')),reference(path)
    if mechanism=='external.row6_rope_clip4096':
        if report.get('status')!='ROW6_TWO_OWNERS_COMPLETE_4096_THRESHOLD_8K_DEPLOYMENT':
            raise ValueError('ITEM_ROW6_NOT_CLOSED')
        from row6_product import validate_short_negative
        validate_short_negative(report['short_negative'])
        return dict(missing_permit=report['missing_permit'],negative_audit=report['after_negative'],
                    wall_seconds=report.get('wall_seconds')),None
    raise ValueError('ITEM_REPORT_FORMAT_NOT_REVIEWED')


def summarize(directory, review_path, mechanism, release_source, release_tag):
    directory = Path(directory)
    mapping = load(directory / 'sources.json')['files']
    reviews = load(review_path)
    if len(reviews)!=1:raise ValueError('SINGLE_ITEM_REVIEW_REQUIRED')
    review=reviews[0]
    ref = mapping[review['original']['remote_name']]
    path = directory / ref['local']
    if reference(path)['sha256'] != ref['sha256']:
        raise ValueError('ITEM_ORIGINAL_SHA_MISMATCH')
    if review['original']['sha256']!=ref['sha256']:raise ValueError('ITEM_REVIEW_ORIGINAL_MISMATCH')
    if review['status'] != 'PASSED' or review['issues']:
        raise ValueError('ITEM_REVIEW_NOT_PASSED')
    raw = load(path)
    if raw.get('identity',{}).get('mechanism')!=mechanism:raise ValueError('ITEM_MECHANISM_MISMATCH')
    report_path = directory / 'window-report-snapshot.json'
    report = load(report_path)
    item,negative_supplement=report_item(report,mechanism,directory,mapping)
    audits = item['negative_audit']
    if (item['missing_permit']['exit_code'] != 4 or sorted(r['rank'] for r in audits) != [0, 1]
            or any(r.get(k) != 0 for r in audits for k in ('leases', 'owners', 'bindings', 'wrappers'))):
        raise ValueError('ITEM_NEGATIVE_NOT_PROVEN')
    scopes = raw['scopes'] + [raw['reopen_scope']]
    if len(scopes) != 3 or [s['owner'] for s in scopes] != review['owners']:
        raise ValueError('ITEM_THREE_CYCLE_OWNER_MISMATCH')
    if any(s['worker_identity'] != scopes[0]['worker_identity'] for s in scopes):
        raise ValueError('ITEM_WORKERS_CHANGED')
    return dict(status='THREE_CYCLES_REVIEWED', mechanism=mechanism,
        release_source=release_source, release_tag=release_tag,
        source_manifest_sha256=review['source_manifest_sha256'],
        implementation_sha256=raw['implementation_sha256'], review=reference(review_path),
        negative_report=reference(report_path), negative_supplement=negative_supplement,
        negative=dict(exit_code=4, all_rank_zero=True),
        cycles=[dict(cycle=i, owner=s['owner'], ranks=s['evidence']['ranks']) for i, s in enumerate(scopes)],
        worker_identity=scopes[0]['worker_identity'],
        wall_seconds=item['wall_seconds'], closing=raw['service_closing'],
        original_index=reference(directory / 'sources.json'), formal_qualification=False,
        pending=['final_release_equivalence_or_cross_process', 'L3', 'P5'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('directory', 'review', 'mechanism', 'release-source', 'release-tag', 'output'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    result = summarize(a.directory, a.review, a.mechanism, a.release_source, a.release_tag)
    with Path(a.output).open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2); f.write('\n')
    print(json.dumps(dict(mechanism=result['mechanism'], status=result['status'],
        wall_seconds=result['wall_seconds'], formal_qualification=False)))
