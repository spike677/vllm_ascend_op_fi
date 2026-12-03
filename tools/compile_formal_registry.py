"""Compile a trusted R7 admission artifact from verified prior evidence and review.

The output is a candidate authority input, not an R7 NPU acceptance result.
The frontend L3 view only supplies the exact admission token for the candidate.
"""
import argparse,copy,hashlib,json,zipfile
from pathlib import Path
from dcatpfi_tools.records import load,verify_l3,verify_evidence,digest
from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate,RUNTIME_PACKAGES


def runtime_identity(wheels):
    files={}
    roots={name:name.replace('.','/')+'/' for name in RUNTIME_PACKAGES}
    for wheel in sorted(Path(wheels).glob('*.whl')):
        with zipfile.ZipFile(wheel) as archive:
            for path in archive.namelist():
                if Path(path).suffix not in ('.py','.json') or '.dist-info/' in path:continue
                for name,prefix in roots.items():
                    if path.startswith(prefix):
                        key=name+'/'+path[len(prefix):]
                        if key in files:raise ValueError('DUPLICATE_INSTALLED_RUNTIME_FILE:'+key)
                        files[key]=hashlib.sha256(archive.read(path)).hexdigest()
    if any(not any(k.startswith(n+'/') for k in files) for n in roots):raise ValueError('ALL_RUNTIME_PACKAGES_REQUIRED')
    return digest(files)


def compile_registry(registration,provenance,candidate,transition,output):
    registration,output=Path(registration),Path(output)
    if output.exists():raise ValueError('NEW_FORMAL_REGISTRY_DIRECTORY_REQUIRED')
    proof=load(provenance);review=load(transition);rows=load(registration/'l3.json')['records'];verify_l3(rows)
    source={r['implementation_sha256'] for r in rows}
    if len(source)!=1:raise ValueError('ONE_REVIEWED_BASELINE_REQUIRED')
    source=source.pop();target=proof['implementation_sha256']
    if review.get('status')!='REVIEWED_AUTHORIZATION_AND_POLICY_ONLY' or review.get('before_implementation_sha256')!=source or review.get('after_implementation_sha256')!=target:
        raise ValueError('REVIEWED_EXACT_TRANSITION_REQUIRED')
    records=[]
    for row in rows:
        result=verify_evidence(row,registration)
        if result['status']!='PASSED':raise ValueError('BASELINE_EVIDENCE_NOT_PASSED')
        chain=load(registration/row['release_chain']['path']);env=load(registration/chain['final_environment']['path'])
        records.append(dict(l3=row,environment=env))
    doc=dict(schema='dcat.product.formal_l3.v1',source='BLUE_COMBINATION',runtime_sha256=runtime_identity(Path(candidate)/'wheels'),
        implementation_sha256=target,native_sha256={k:v['sha256'] for k,v in proof['manifest']['native'].items()},
        transition=dict(reviewed=True,source_implementation_sha256=source,target_implementation_sha256=target,
                        review_sha256=hashlib.sha256(Path(transition).read_bytes()).hexdigest()),records=records)
    validate(doc);output.mkdir(parents=True)
    raw=(json.dumps(doc,ensure_ascii=False,indent=2)+'\n').encode();(output/'formal-registry.json').write_bytes(raw)
    sha=hashlib.sha256(raw).hexdigest();front=[]
    for row in rows:
        r=copy.deepcopy(row);r.pop('registration_sha256')
        r.update(admission_record_sha256=digest(dict(registry=sha,l3=row['registration_sha256'])),
            candidate_transition=dict(source_implementation_sha256=source,target_implementation_sha256=target,
            r7_execution_verified=False,policy='PRIOR_EVIDENCE_PLUS_REVIEWED_TRANSITION; NPU_CHECK_PENDING'))
        r['registration_sha256']=digest(r);front.append(r)
    verify_l3(front)
    (output/'candidate-frontend-l3.json').write_text(json.dumps(dict(records=front),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    report=dict(status='TRUSTED_CANDIDATE_COMPILED_NPU_PENDING',registry_sha256=sha,runtime_sha256=doc['runtime_sha256'],
        source_implementation_sha256=source,target_implementation_sha256=target,records=len(rows),qualification_granted=False)
    (output/'compile-review.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8');return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('registration','provenance','candidate','transition','output'):p.add_argument('--'+k,required=True)
    print(json.dumps(compile_registry(**vars(p.parse_args()))))
