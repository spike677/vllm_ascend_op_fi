"""Assemble B.2 authority only after every planned final chain is verified."""
import argparse,copy,hashlib,json,sys
from pathlib import Path


def prepare(queue,plan,provenance,candidate,reference,output):
    repo=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(repo/'experiments/q38_a2_full_20261201'))
    from final_registration import build
    from tools.compile_formal_registry import runtime_identity
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
    load=lambda p:json.loads(Path(p).read_bytes())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    q,p,proof,old=map(load,(queue,plan,provenance,reference));out=Path(output)
    expected={r['mechanism'] for r in p['items']}
    if len(expected)!=49 or p['implementation_sha256']!=proof['implementation_sha256']:
        raise ValueError('EXACT_49_CURRENT_PLAN_REQUIRED')
    if out.exists():raise ValueError('NEW_AUTHORITY_DIRECTORY_REQUIRED')
    bundles={};sources=[]
    for group in q['groups']:
        if group['status']!='FINAL_CHAINS_VERIFIED':raise ValueError('ALL_FINAL_CHAINS_REQUIRED:'+group['group'])
        report=load(group['review'])
        if report['status']!='B2_FINAL_CHAINS_VERIFIED' or report['implementation_sha256']!=p['implementation_sha256']:
            raise ValueError('CURRENT_IDENTITY_REVIEW_REQUIRED')
        for row in report['items']:
            name=row['mechanism']
            if name in bundles or name not in expected:raise ValueError('EXACT_ONCE_MECHANISM_REQUIRED')
            bundles[name]=row['bundle']
        sources.append(dict(path=group['review'],sha256=sha(group['review']),archive_sha256=group['archive_sha256']))
    if set(bundles)!=expected:raise ValueError('MISSING_FINAL_CHAINS')
    # The existing builder reopens and verifies the full evidence chain. A
    # group's progress flag alone cannot authorize any record.
    metadata=load(repo/'dcatpfi_tools/metadata.json')['mechanisms']
    result=build([bundles[n] for n in sorted(bundles)],p['implementation_sha256'],metadata,out)
    rows=load(out/'l3.json')['records'];records=[]
    for row in rows:
        chain=load(out/row['release_chain']['path'])
        records.append(dict(l3=row,environment=load(out/chain['final_environment']['path'])))
    review=dict(status='CURRENT_IDENTITY_FINAL_CHAINS_VERIFIED',implementation_sha256=p['implementation_sha256'],
        sources=sources,technical_reference=dict(path=str(reference),sha256=sha(reference)),
        note='Fresh final cycles and L3. Technical target expectations retain the reviewed framework bytes; live admission must check them again.')
    raw=(json.dumps(review,indent=2)+'\n').encode();(out/'authority-review.json').write_bytes(raw)
    doc=dict(schema='dcat.product.formal_l3.v2',source='BLUE_COMBINATION',
        runtime_sha256=runtime_identity(Path(candidate)/'wheels'),implementation_sha256=p['implementation_sha256'],
        native_sha256={k:v['sha256'] for k,v in proof['manifest']['native'].items()},
        transition=dict(reviewed=True,source_implementation_sha256=p['implementation_sha256'],
            target_implementation_sha256=p['implementation_sha256'],review_sha256=hashlib.sha256(raw).hexdigest()),
        records=records,technical_review={n:copy.deepcopy(old['technical_review'][n]) for n in sorted(expected)})
    if doc['runtime_sha256']!=p['runtime_sha256']:raise ValueError('FINAL_WHEEL_RUNTIME_CHANGED')
    validate(doc)
    (out/'formal-registry.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    result.update(status='FINAL_L3_AUTHORITY_COMPILED_LIVE_ADMISSION_PENDING',registry_sha256=sha(out/'formal-registry.json'))
    (out/'compile-review.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('queue','plan','provenance','candidate','reference','output'):parser.add_argument('--'+name,required=True)
    print(json.dumps(prepare(**vars(parser.parse_args()))))
