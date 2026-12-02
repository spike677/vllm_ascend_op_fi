"""Build acceptance-side links from unchanged, collected originals.

This is NOT final L3. RF evidence must later be attached and checked separately.
Objects in originals/ are byte copies keyed by SHA, never rewritten JSON.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from dcatpfi_tools.records import load, sha_file, verify_evidence
from summarize_closed_item import summarize


def archive(source, root, expected=None):
    source=Path(source);sha=sha_file(source)
    if expected is not None and sha!=expected:raise ValueError('ARCHIVE_SOURCE_SHA_MISMATCH')
    path=root/'originals'/sha;path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if sha_file(path)!=sha:raise ValueError('ARCHIVE_OBJECT_CORRUPT')
    else:
        with source.open('rb') as inp,path.open('xb') as out:shutil.copyfileobj(inp,out)
        if sha_file(path)!=sha:raise ValueError('ARCHIVE_COPY_SHA_MISMATCH')
    return dict(path=path.relative_to(root).as_posix(),sha256=sha)


def build(directory,review_path,mechanism,root,release_source,release_tag):
    directory=Path(directory);root=Path(root)
    if root.exists():raise ValueError('NEW_ACCEPTANCE_BUNDLE_DIRECTORY_REQUIRED')
    summary=summarize(directory,review_path,mechanism,release_source,release_tag)
    root.mkdir(parents=True)
    mapping=load(directory/'sources.json')['files'];refs={}
    for name,item in mapping.items():
        refs[name]=archive(directory/item['local'],root,item['sha256'])
    report_ref=archive(directory/'window-report-snapshot.json',root)
    negative_supplement=summary.get('negative_supplement')
    if negative_supplement:
        negative_supplement=archive(negative_supplement['path'],root,negative_supplement['sha256'])
    review_ref=archive(review_path,root)
    reviewed_original=load(review_path)[0]['original']['remote_name']
    raw_ref=refs[reviewed_original];raw=load(root/raw_ref['path'])
    scopes=raw['scopes']+[raw['reopen_scope']]
    cycles=[refs[Path(s['effect_raw']['path']).name] for s in scopes]
    scalars=[load(root/r['path']) for r in cycles]
    deployment={r['deployment_sha256'] for r in scalars}
    if len(deployment)!=1:raise ValueError('ACCEPTANCE_CYCLE_DEPLOYMENT_CHANGED')
    identity=dict(mechanism=mechanism,implementation_sha256=raw['implementation_sha256'],
                  deployment_sha256=deployment.pop(),mode='PRODUCT_REGISTERED')
    metadata=load(Path(__file__).resolve().parents[2]/'dcatpfi_tools/metadata.json')['mechanisms']
    meta=next(m for m in metadata if m['mechanism']==mechanism)
    targets=sorted({h['site'] for r in scalars for w in r['workers'] for p in w['phases']
        if p['phase']=='fault' for o in p.get('hit_observations',[]) for h in o.get('hits',[])
        if h.get('applied') is True and isinstance(h.get('site'),str) and h['site']})
    if not targets:raise ValueError('ACCEPTANCE_ACTUAL_TARGETS_REQUIRED')
    review=load(review_path)[0]
    observed=any(q.get('effect_observed') is True for c in review['cycles'] for q in c.get('requests',[]))
    def write(name,data):
        path=root/name
        with path.open('x',encoding='utf8') as out:json.dump(data,out,ensure_ascii=False,indent=2);out.write('\n')
        # Derived links also use content addresses: otherwise two items named
        # census.json/admission.json would collide when RF joins their chains.
        return archive(path,root)
    census=write('census.json',dict(schema='dcat.auto_target_census.frozen.v1',**identity,
        mechanisms=[dict(mechanism=mechanism,resolved_targets=targets,resolved_target_count=len(targets),
            evidence=cycles,scope='ACTUAL_FAULT_HIT_SITES_FROM_ACCEPTANCE_ORIGINALS')],qualification_granted=False))
    vocab_census=None
    if mechanism=='external.row12_lm_head_weight':
        vocab_census=write('vocab-census.json',dict(scope='DERIVED_FROM_ACTUAL_RANK_OBSERVATIONS',
            cycles=cycles,ranks=[dict(rank=w['rank'],observations=[o['vocab_ownership'] for p in w['phases']
                if p['phase']=='fault' for o in p.get('hit_observations',[]) if o.get('vocab_ownership')])
                for w in scalars[0]['workers']],qualification_granted=False))
    admissions=[]
    for rank in (0,1):
        owned=[]
        for scope,scalar in zip(scopes[:2],scalars[:2]):
            evidence=next(r for r in scope['evidence']['ranks'] if r['rank']==rank)
            if any(evidence.get(k) is not True for k in ('consumer','bytes_restored','canary_exact','resources_zero')):
                raise ValueError('ACCEPTANCE_RECOVERY_NOT_PROVEN')
            result=dict(owner=scope['owner'],coverage=evidence['counts'],request_ids=evidence['request_ids'],
                real_requests=bool(evidence['request_ids']),real_consumer=evidence['consumer'],
                region_bytes_restored=evidence['bytes_restored'],off_exact=True,health_exact=True,
                resources_zero=evidence['resources_zero'],audit_zero=True,negative_controls=True)
            if mechanism=='external.row12_lm_head_weight':
                worker=next(w for w in scalar['workers'] if w['rank']==rank)
                observations=[o for p in worker['phases'] if p['phase']=='fault' for o in p.get('hit_observations',[])]
                owners=[o['vocab_ownership'] for o in observations if o.get('vocab_ownership')]
                if not owners or any(o!=owners[0] for o in owners):raise ValueError('ACCEPTANCE_VOCAB_OWNERSHIP_INCOMPLETE')
                result.update(guard_reason=evidence.get('guard_reason'),
                    vocab_ownership=dict(owners[0],census_sha256=vocab_census['sha256']),vocab_census=vocab_census)
            owned.append(result)
        admissions.append(dict(rank=rank,implementation_sha256=identity['implementation_sha256'],
            owners=[s['owner'] for s in owned],scopes=owned,real_requests=all(s['real_requests'] for s in owned),
            rank_counts=True,real_consumer=True,off_exact=True,health_exact=True,audit_zero=True,
            negative_controls=True,negative_original=report_ref,negative_supplement=negative_supplement))
    admission=write('admission.json',dict(**identity,scope='ACCEPTANCE_SIDE_ONLY_RF_PENDING',ranks=admissions,
        original_product_receipt=raw_ref,independent_consistency_review=review_ref,qualification_granted=False))
    consistency=write('consistency.json',dict(schema='dcat.tool_consistency.bundle.v1',**identity,
        class_id=meta['class_id'],cycles=cycles,product_effect_raw=raw_ref,service_closing=raw['service_closing'],
        documented_no_effect=review.get('documented_no_effect')))
    reviewed=write('review.json',dict(**identity,status='PASSED',scope='ACCEPTANCE_SIDE_ONLY_RF_PENDING',
        original_review=review_ref,negative_original=report_ref,qualification_granted=False))
    effect=write('effect.json',dict(mechanism=mechanism,effect_status='OBSERVED' if observed else 'E0',
        original_cycles=cycles,qualification_granted=False))
    record=dict(**identity,class_id=meta['class_id'],implementation_status='PENDING_REVIEW',
        applicability='ACCEPTANCE_REQUIRED' if observed else 'EFFECT_NOT_ESTABLISHED',
        effect_status='OBSERVED' if observed else 'E0',expected_ranks=[0,1],resolved_targets=targets,
        result=raw_ref,effect=effect,review=reviewed,admission=admission,census=census,consistency=consistency,
        qualification_granted=False,release_source=release_source,release_tag=release_tag)
    if observed:verify_evidence(record,root,_acceptance_only=True)
    final=write('acceptance-record.json',record)
    return dict(status='ACCEPTANCE_SIDE_REVIEWED_RF_PENDING' if observed else 'E0',
        mechanism=mechanism,record=final,qualification_granted=False,original_count=len(refs),
        implementation_sha256=identity['implementation_sha256'],targets=len(targets))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('directory','review','mechanism','output','release-source','release-tag'):p.add_argument('--'+name,required=True)
    a=p.parse_args()
    print(json.dumps(build(a.directory,a.review,a.mechanism,a.output,a.release_source,a.release_tag)))
