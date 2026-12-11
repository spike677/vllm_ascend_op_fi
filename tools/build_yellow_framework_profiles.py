"""Assemble existing yellow evidence without substituting a blue image identity."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206'
def read(p):return json.loads(p.read_bytes())
def ref(p):return dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def build():
    common=DOC/'public030/full-common-tree-evidence.json'
    stack=DOC/'public030/stack-profile-030.json'
    preflight=DOC/'entry-audit-20261207/ca63-030-preflight-receipt.json'
    task=DOC/'entry-audit-20261207/yellow86-ca63-execution-taskbook.md'
    source=read(stack);receipt=read(preflight)
    profiles={
        'yellow86':dict(image_id=receipt['image_id'],repo_digest=None,image_name='quay.io/ascend/vllm-ascend:v0.30.0',
            identity_status='HISTORICAL_TASKBOOK_EXPECTATION; CURRENT_INSTALLATION_NOT_RECONFIRMED',
            evidence=[ref(task),ref(preflight)],
            known_stack=dict(driver='26.1.0',firmware='9.0.0.6.200',cann_toolkit='9.2.1',
                             cann_inner='V100R001C12SPC002B201'),
            source_preflight=dict(candidate=receipt['candidate'],status=receipt['status'],
                                  counts=receipt['stack_counts']),
            missing=['current image digest and installed source manifest',
                     'current torch/torch_npu/vLLM/vLLM-Ascend and plugin inventory',
                     'all-worker current callable/source binding and group members',
                     'latest candidate same-image installation and live tests']),
        'yellow87':dict(image_id=None,repo_digest=None,image_name='0.30 with site additions (lmcache_plus)',
            identity_status='COMMON_PYTHON_COMPARISON_RECEIVED; COMPLETE_IMAGE_IDENTITY_PENDING',
            evidence=[ref(common),ref(stack)],known_stack={},
            common_python=read(common),reviewed_public_sources=source['entries'],
            source_commits=source['expected_common_manifests'],
            missing=['actual image config ID and RepoDigest',
                     '55 extra Python files with SHA and build/plugin origin',
                     'operator-to-generated-file mapping for 52 generated TBE files',
                     'current binary libraries, torch/torch_npu/CANN/driver/firmware identity',
                     'actual TP/EP/PCP/DCP members and current source/callable binding'])}
    out=DOC/'entry-audit-20261207/yellow-framework-profiles-20261211';out.mkdir(exist_ok=True)
    for site,profile in profiles.items():
        profile.update(schema='dcat.yellow-framework-profile-preparation.v1',site=site,
            executable=False,qualification_granted=False,status='STATIC_PREPARATION_INCOMPLETE',
            launch_authorized=False,notes='Reuse archived facts; historical ca63 guards are not a latest-candidate qualification.')
        (out/(site+'.json')).write_bytes((json.dumps(profile,ensure_ascii=False,indent=2)+'\n').encode())
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('yellow*.json'))}
    (out/'manifest.json').write_bytes((json.dumps(manifest,indent=2)+'\n').encode())
    print(json.dumps(manifest))
if __name__=='__main__':build()
