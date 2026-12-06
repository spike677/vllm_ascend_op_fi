"""Package reviewed c23 bytes; never rebuild a wheel or change admission."""
import argparse,hashlib,json,pathlib,shutil,tarfile,zipfile
from verify_rc11_archives import verify as verify_archive

SOURCE='0f8fa3d93359ae79ea54a8f540f63dd8cedc93b2605297c76e9e5cfeb5cb748c'
COMMIT='4911067b975be07ab37f4cd13db07be9536f37c5'
DAILY_WINDOWS={'a06','a14'}
L3_WINDOWS={'a15','a16','a17','a18'}
NATIVE={'libdcat_postwrite.so':'d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274',
        'libb3_hccl_quant.so':'379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17',
        'libb3_quant_cpu.so':'7dc98cfe05c5e8aa4cc24950c84da28277b4dba9f362c3dbf9602e68e77b2627'}
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(pathlib.Path(p).read_bytes())
def need(value,reason):
    if not value:raise ValueError('RC11_RELEASE_'+reason)
def write(p,v):pathlib.Path(p).write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf8',newline='\n')


def check_candidate(stage):
    c=stage/'candidate';manifest=load(c/'source-manifest.json');meta=load(c/'prepare.json')
    need(sha(c/'source-manifest.json')==meta['source_manifest_sha256']==SOURCE,'SOURCE')
    need(len(manifest)==meta['files']==111,'SOURCE_COUNT')
    need(sha(c/'input.tar.gz')==meta['archive_sha256'],'SOURCE_ARCHIVE')
    with tarfile.open(c/'input.tar.gz') as archive:
        for name,h in manifest.items():
            member=archive.getmember('source/'+name)
            need(member.isfile() and hashlib.sha256(archive.extractfile(member).read()).hexdigest()==h,'SOURCE_BYTES:'+name)
    need(sha(c/meta['wheel'])==meta['wheel_sha256'],'WHEEL')
    with zipfile.ZipFile(c/meta['wheel']) as wheel:
        for name,h in manifest.items():
            if not name.endswith('.py') or not name.startswith(('fault_injection/','dcatpfi_tools/','src/')):continue
            need(hashlib.sha256(wheel.read(name.removeprefix('src/'))).hexdigest()==h,'WHEEL_BYTES:'+name)
    for name in ('cpu.json','cpu-container.json'):
        r=load(c/name);need(r['status']=='PASSED' and r['tests']==191 and not r['errors'] and not r['failures'] and r['source_manifest_sha256']==SOURCE,'CPU:'+name)
        need(r['files'] and all(manifest.get(p)==h for p,h in r['files'].items()),'CPU_BYTES:'+name)
    r=load(c/'no-device.json');need(r['status']=='PASSED' and r['source_manifest_sha256']==SOURCE and r['no_devices'] is True,'NO_DEVICE')
    for name,h in manifest.items():
        if not name.endswith('.py') or not name.startswith(('fault_injection/','dcatpfi_tools/','src/')):continue
        module=name.removeprefix('src/').removesuffix('.py').replace('/','.').removesuffix('.__init__')
        v=r['installed'][module]
        need(v['sha256']==h and '/site-packages/' in v['path'] and '/source/' not in v['path'],'INSTALLED_PATH:'+module)
    dependencies=load(c/'dependencies.json');need(len(dependencies)==3,'DEPENDENCY_COUNT')
    for name,h in dependencies.items():need(sha(stage/'dependencies'/name)==h,'DEPENDENCY:'+name)
    for name,h in NATIVE.items():need(sha(stage/'native'/name)==h,'NATIVE:'+name)
    return dict(source_manifest_sha256=SOURCE,source_commit=COMMIT,wheel_sha256=meta['wheel_sha256'],dependencies=dependencies,native=NATIVE)


def check_evidence(stage):
    decision=load(stage/'checks/registration-decision.json');bundle=load(stage/'checks/registration-bundle.json')
    need(decision['status']=='L3_REGISTRATION_APPROVED' and decision['source_manifest_sha256']==SOURCE,'REGISTRATION_DECISION')
    need(decision['review_bundle_sha256']==sha(stage/'checks/registration-bundle.json'),'DECISION_BINDING')
    need(bundle['status']=='READY_FOR_REGISTRATION_DECISION' and bundle['source_manifest_sha256']==SOURCE,'REVIEW_BUNDLE')
    need(bundle['public_count']==65 and bundle['internal_count']==67,'COVERAGE')
    names={r['public_name'] for r in bundle['entries']}
    need(len(names)==65 and {r['public_name'] for r in decision['entries']}==names,'DECISION_COVERAGE')
    need(all(r['status']=='REGISTERED' for r in decision['entries']),'UNREGISTERED_ITEM')
    daily=load(stage/'checks/a14-daily-review.json')
    need(daily['status']=='ALL_30_DAILY_BITWISE_EQUAL' and len(daily['records'])==30 and daily['source_manifest_sha256']==SOURCE,'DAILY')
    need(all(r['status']=='BITWISE_DAILY_EQUIVALENCE_PASSED' and r['full_logits_compared'] is True and r['normalization_used'] is False for r in daily['records']),'DAILY_BYTES')
    index=load(stage/'checks/originals-index.json');need(index['status']=='ALL_ORIGINALS_VERIFIED','ORIGINAL_INDEX')
    need({r['window'] for r in index['records']}==DAILY_WINDOWS|L3_WINDOWS,'ORIGINAL_WINDOWS')
    original_reviews=[verify_archive(stage/'originals'/(r['window']+'-originals.tar.gz'),r) for r in index['records']]
    for r in index['records']:
        if r['window'] in DAILY_WINDOWS:continue
        review=stage/'checks'/(r['window']+'-registration-review.json')
        need(sha(review)==r['review_sha256'],'WINDOW_REVIEW_SHA')
        v=load(review);need(v['status']=='WINDOW_REVIEW_PASSED' and v['source_manifest_sha256']==SOURCE and v['original_manifest_sha256']==r['original_manifest_sha256'],'WINDOW_REVIEW')
    return dict(public_names=65,internal_recipes=67,registration_decision_sha256=sha(stage/'checks/registration-decision.json'),originals=original_reviews)


def build(stage,destination,tag):
    stage=pathlib.Path(stage).resolve();destination=pathlib.Path(destination).resolve()
    need(not destination.exists(),'DESTINATION_EXISTS')
    candidate=check_candidate(stage);evidence=check_evidence(stage)
    need((stage/'README.md').is_file() and (stage/'docs/c23-public-impact.json').is_file(),'DOCUMENTS')
    release=dict(version='B.3-rc1.1',tag=tag,candidate='full-c23-r2',**candidate,
                 public_names=65,internal_recipes=67,registered=65,latest_switched=False,
                 registration_scope='exact A2 / Qwen3.8 / 0.26 / TP2 acceptance combination recorded in checks/registration-decision.json',
                 runtime_admission_changed=False,screenshot_baseline='c22 / rc1',daily_bitwise_comparisons=30,
                 originals_location='Companion original archives next to the ZIP; SHA-bound in checks/originals-index.json')
    write(stage/'release.json',release);write(stage/'checks/release-review.json',dict(status='PASSED',candidate=candidate,evidence=evidence))
    excluded={'manifest.json','SHA256SUMS','INPUTS-PREPARED.json'}
    files={p.relative_to(stage).as_posix():sha(p) for p in sorted(stage.rglob('*')) if p.is_file() and p.relative_to(stage).parts[0]!='originals' and p.name not in excluded}
    write(stage/'manifest.json',files)
    sums=dict(files,**{'manifest.json':sha(stage/'manifest.json')})
    (stage/'SHA256SUMS').write_text(''.join(h+'  '+n+'\n' for n,h in sorted(sums.items())),encoding='ascii',newline='\n')
    destination.mkdir(parents=True);zpath=destination/'blue-b3-rc1.1.zip'
    with zipfile.ZipFile(zpath,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name in sorted([*files,'manifest.json','SHA256SUMS']):archive.write(stage/name,name)
    for name in ('release.json','manifest.json','SHA256SUMS'):shutil.copyfile(stage/name,destination/name)
    # Keep independent archives outside the ZIP, so each original remains addressable by its own SHA.
    for record in load(stage/'checks/originals-index.json')['records']:
        p=stage/'originals'/(record['window']+'-originals.tar.gz')
        need(p.stat().st_size<95*1024**2,'ARCHIVE_REQUIRES_SPLIT:'+p.name)
        shutil.copyfile(p,destination/p.name)
    receipt=dict(status='BUILT_PENDING_INDEPENDENT_BUNDLE_REVIEW',zip=zpath.name,zip_sha256=sha(zpath),zip_bytes=zpath.stat().st_size,**release)
    write(destination/'build.json',receipt);return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('destination');p.add_argument('--tag',required=True);a=p.parse_args()
    print(json.dumps(build(a.stage,a.destination,a.tag)))
