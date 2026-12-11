"""Seal reviewed prospective predictions, not a product release or qualification."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile
from framework_analysis.composition_v3 import digest


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_bytes())
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def freeze(preview,product,candidate,output,commit,calibration):
    preview,product,candidate,output,calibration=map(Path,(preview,product,candidate,output,calibration))
    assert re.fullmatch('[0-9a-f]{40}',commit),'FROZEN_SOURCE_COMMIT_REQUIRED'
    assert not output.exists(),'FROZEN_OUTPUT_EXISTS'
    for name,h in read(preview/'SHA256SUMS.json').items():
        assert Path(name).name==name and sha(preview/name)==h,'PREVIEW_BYTES_CHANGED'
    summary=read(preview/'summary.json')
    assert summary['all_four_models_ready'] and not summary['model_identity_gaps']
    assert {(r['model'],r['image']) for r in summary['models']}=={(m,i) for m in ('glm','v2lite','glm51','deepseek_v41') for i in ('026','qwen4')}
    manifest=read(preview/'product-b3-manifest.json')
    for name,h in manifest.items():assert sha(product/name)==h,'FREEZE_PRODUCT_CHANGED'
    candidate_manifest=read(candidate/'source-manifest.json');identity=read(candidate/'prepare.json')
    assert sha(candidate/'source-manifest.json')==identity['source_manifest_sha256']
    assert sha(candidate/'input.tar.gz')==identity['archive_sha256']
    for name,h in candidate_manifest.items():assert sha(product/name)==h,'FREEZE_CANDIDATE_CHANGED'
    cpu=read(candidate/'cpu.json');assert cpu['status']=='PASSED' and cpu['errors']==cpu['failures']==0
    assert all(candidate_manifest[name]==h for name,h in cpu['files'].items()),'FREEZE_CPU_SOURCE_CHANGED'
    installed={}
    for image in ('026','qwen4'):
        path=candidate/('daily-install-'+image+'-r3/check.json');x=read(path)
        assert x['status']=='PASSED' and x['skipped']==0 and not x['source_imports']
        assert x['source_manifest_sha256']==identity['source_manifest_sha256']
        core=x['p3_core'];assert core['errors']==core['failures']==core['skipped']==0
        installed[image]=dict(sha256=sha(path),base=x['tests'],core=core['tests'])
    with zipfile.ZipFile(preview/'proofs.zip') as z:
        for model in summary['models']:
            assert model['total']==67 and model['unknown_fraction']<=0.15 and model['freeze_threshold_passed']
            table=read(preview/(model['model']+'-'+model['image']+'.json'))
            assert len(table['rows'])==67 and len({r['internal_name'] for r in table['rows']})==67
            for row in table['rows']:
                proof=json.loads(z.read(row['proof_member']));assert digest(proof)==row['proof_sha256'],'FREEZE_ROW_PROOF_CHANGED'
                assert proof['prediction']['state']==row['state']
                if row['state']=='EXPECTED_OPEN':assert proof['runtime_static_gate']['eligible_for_role_trial'] is True
    audit=read(calibration);assert audit['prospective_scoring'] is False and audit['prospective_accuracy'] is None
    output.mkdir(parents=True)
    for path in preview.iterdir():
        if path.name!='SHA256SUMS.json':shutil.copyfile(path,output/path.name)
    for item in summary['models']:
        p=output/(item['model']+'-'+item['image']+'.json');table=read(p);table['status']='FROZEN_PROSPECTIVE_V3';write(p,table)
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    summary.update(status='FROZEN_PROSPECTIVE_V3',frozen_at=now,source_commit=commit,product_candidate=identity,
        preview_manifest_sha256=sha(preview/'SHA256SUMS.json'),calibration_sha256=sha(calibration),
        cpu=dict(tests=cpu['tests'],skipped=cpu['skipped'],sha256=sha(candidate/'cpu.json')),installed=installed,
        prospective_accuracy=None,prior_versions_unchanged=True,no_new_v2_glm_window_before_freeze=True)
    write(output/'summary.json',summary)
    shutil.copyfile(calibration,output/'retrospective-calibration.json')
    write(output/'SHA256SUMS.json',{p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name!='SHA256SUMS.json'})
    print(json.dumps(dict(status=summary['status'],path=str(output),source_commit=commit,manifest_sha256=sha(output/'SHA256SUMS.json'),frozen_at=now,qualification_granted=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('preview','product','candidate','output','commit','calibration'):parser.add_argument(name)
    freeze(**vars(parser.parse_args()))
