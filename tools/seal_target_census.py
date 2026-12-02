"""Seal final target metadata only from a frozen source and current deployment.

The mechanism review remains separate. A census never grants qualification.
"""
import argparse,hashlib,json
from pathlib import Path
from tools.q38_target_census import build


def session_digests(report):
    found=set()
    def visit(value):
        if isinstance(value,dict):
            if value.get('session_deployment_sha256'):found.add(value['session_deployment_sha256'])
            if value.get('mode') in ('PRODUCT_ACCEPTANCE_ONLY','PRODUCT_REGISTERED') and value.get('registration_sha256'):
                found.add(value['registration_sha256'])
            for k,v in value.items():
                if k not in ('source_manifest','registration'):visit(v)
        elif isinstance(value,list):
            for v in value:visit(v)
    visit(report);return found


def seal(repo,evidence,*,implementation_sha256,source_manifest_sha256,deployment_sha256):
    from dcatpfi_tools.records import hexsha
    if not all(hexsha(s) for s in (implementation_sha256,source_manifest_sha256,deployment_sha256)):
        raise ValueError('CENSUS_FROZEN_IDENTITIES_REQUIRED')
    evidence=Path(evidence);manifest=evidence.parent/'source_manifest.json'
    if not manifest.is_file() or hashlib.sha256(manifest.read_bytes()).hexdigest()!=source_manifest_sha256:
        raise ValueError('CENSUS_SOURCE_MANIFEST_MISMATCH')
    receipts=list(evidence.glob('product_http_*.json'))
    if (evidence/'report.json').is_file():receipts.append(evidence/'report.json')
    if not receipts:raise ValueError('CENSUS_FROZEN_RECEIPT_REQUIRED')
    identities=set();observed_mechanisms=set();raw=[]
    for p in receipts:
        data=json.loads(p.read_bytes())
        if data.get('source_manifest_sha256')!=source_manifest_sha256:
            raise ValueError('CENSUS_RECEIPT_SOURCE_MISMATCH')
        identities.update(session_digests(data))
        if data.get('mechanism'):observed_mechanisms.add(data['mechanism'])
        observed_mechanisms.update(m['mechanism'] for m in data.get('mechanisms',[]))
        raw.append(dict(path=p.relative_to(repo).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    if identities!={deployment_sha256}:raise ValueError('CENSUS_DEPLOYMENT_IDENTITY_UNPROVEN')
    census=build(Path(repo),evidence);entries=[]
    for r in census['entries']:
        if r['mechanism'] not in observed_mechanisms:continue
        if not r['actual_targets']:raise ValueError('CENSUS_ACTUAL_TARGETS_MISSING:'+r['mechanism'])
        entries.append(dict(mechanism=r['mechanism'],resolved_targets=r['actual_targets'],
            resolved_target_count=len(r['actual_targets']),consumer_operators=r['consumer_operators'],
            evidence=[dict(e,scope='FROZEN_SOURCE_OBSERVATION_NOT_QUALIFICATION') for e in r['evidence']]))
    if {r['mechanism'] for r in entries}!=observed_mechanisms:raise ValueError('CENSUS_MECHANISM_SET_MISMATCH')
    return dict(schema='dcat.auto_target_census.frozen.v1',implementation_sha256=implementation_sha256,
        source_manifest_sha256=source_manifest_sha256,deployment_sha256=deployment_sha256,
        mechanisms=entries,receipts=raw,qualification_granted=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--evidence',type=Path,required=True)
    for name in ('implementation-sha256','source-manifest-sha256','deployment-sha256'):p.add_argument('--'+name,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=seal(a.repo.resolve(),a.evidence.resolve(),implementation_sha256=a.implementation_sha256,
        source_manifest_sha256=a.source_manifest_sha256,deployment_sha256=a.deployment_sha256)
    with a.output.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
