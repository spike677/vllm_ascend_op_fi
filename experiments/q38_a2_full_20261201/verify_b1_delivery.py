"""Verify a separately unpacked B.1 delivery with its installed wheels."""
import argparse,hashlib,json,sys,zipfile,tarfile,tempfile
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def require(ok,code):
    if not ok:raise ValueError(code)

def verify(root):
    root=Path(root).resolve();manifest=load(root/'manifest.json');names=set()
    require(manifest['status']=='P5_B1_VERIFIED','B1_FINAL_MANIFEST_REQUIRED')
    for row in manifest['files']:
        p=root/row['path'];require(row['path'] not in names and p.resolve().is_relative_to(root),'B1_MANIFEST_PATH')
        require(p.is_file() and p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'B1_FILE_SHA:'+row['path']);names.add(row['path'])
    proof=load(root/'reports/b1-f3268027-provenance.json')
    require(proof['implementation_sha256']==manifest['implementation_sha256'],'B1_IDENTITY_CHANGED')
    with zipfile.ZipFile(root/'implementation-source-684.zip') as z:
        expected=proof['manifest']['files']
        require(set(z.namelist())==set(expected),'B1_SOURCE_SET_CHANGED')
        for n,r in expected.items():require(hashlib.sha256(z.read(n)).hexdigest()==r['sha256'],'B1_SOURCE_SHA:'+n)
    for role,n in dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so').items():
        require(sha(root/'native'/n)==proof['manifest']['native'][role]['sha256'],'B1_NATIVE_CHANGED')
    import dcatpfi_tools,dcatpfi_effect
    for mod in (dcatpfi_tools,dcatpfi_effect):require(not Path(mod.__file__).resolve().is_relative_to(root),'B1_USE_INSTALLED_PACKAGES')
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
    authority=root/'registration/formal-registry.json'
    doc=validate(load(authority));require(doc['schema']=='dcat.product.formal_l3.v2' and len(doc['records'])==49,'B1_49_TECHNICAL_RECORDS_REQUIRED')
    require(sha(authority)==manifest['normal_registry_sha256'],'B1_TESTED_NORMAL_REGISTRY_CHANGED')
    sys.path.insert(0,str(root/'build-tools'))
    from review_b1 import check
    archive=root/'evidence/originals.tar.gz'
    require(sha(archive)==load(root/'evidence/collection.json')['archive_sha256'],'B1_ORIGINAL_ARCHIVE_CHANGED')
    with tempfile.TemporaryDirectory(prefix='dcat-b1-review-') as directory:
        target=Path(directory).resolve()
        with tarfile.open(archive,'r:gz') as tar:
            for item in tar.getmembers():
                require(item.isfile() and (target/item.name).resolve().is_relative_to(target),'B1_ARCHIVE_PATH_ESCAPE')
            tar.extractall(target)
        result=check(target,root/'historical-reference')
    require(result['status']=='B1_TECHNICAL_AND_MATH_VERIFIED_AWAIT_ANSWER_REVIEW','B1_NPU_REVIEW_FAILED')
    recorded=load(root/'reports/independent-review.json')
    for key in ('scenarios','measurements','reference_host'):
        # Compare the serialized evidence schema: growth pairs are tuples in
        # memory and arrays in the saved JSON. Values must remain exact.
        require(json.loads(json.dumps(result[key],allow_nan=False))==recorded[key],
                'B1_REVIEW_RESULT_CHANGED:'+key)
    require(result['reference_host']['status']=='REFERENCE_HOST_A2_VERIFIED','B1_REFERENCE_HOST_NOT_VERIFIED')
    require(recorded.get('answer_review',{}).get('abnormal_demonstration_confirmed') is True,'B1_ANSWER_REVIEW_REQUIRED')
    return dict(status='P5_B1_DELIVERY_VERIFIED',files=len(names),historical_measurements=3,scenarios=2,
                installed_modules={m.__name__:str(Path(m.__file__).resolve()) for m in (dcatpfi_tools,dcatpfi_effect)},
                screenshots='AWAIT_OWNER_REAL_SCREENSHOTS',qualification_scope='BLUE_A2_ONLY')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output');a=p.parse_args();r=verify(a.root)
    if a.output:Path(a.output).write_text(json.dumps(r,indent=2)+'\n',encoding='utf8')
    print(json.dumps(r))
