"""Independently check a downloaded rc1.1 ZIP and companion original archives."""
import argparse,hashlib,json,pathlib,zipfile
from verify_rc11_archives import verify as verify_original


def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def verify(path,expected,originals):
    path=pathlib.Path(path);assert sha(path)==expected,'ZIP_SHA'
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist();assert len(names)==len(set(names)),'DUPLICATE_MEMBER'
        assert all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts and '\\' not in n for n in names),'MEMBER_PATH'
        manifest=json.loads(archive.read('manifest.json'));assert set(names)==set(manifest)|{'manifest.json','SHA256SUMS'},'MEMBER_SET'
        for name,h in manifest.items():assert hashlib.sha256(archive.read(name)).hexdigest()==h,'MEMBER_SHA:'+name
        expected_sums=dict(manifest,**{'manifest.json':hashlib.sha256(archive.read('manifest.json')).hexdigest()})
        actual_sums={line.split('  ',1)[1]:line.split('  ',1)[0] for line in archive.read('SHA256SUMS').decode('ascii').splitlines()}
        assert actual_sums==expected_sums,'SUMS'
        release=json.loads(archive.read('release.json'));decision=json.loads(archive.read('checks/registration-decision.json'))
        bundle=json.loads(archive.read('checks/registration-bundle.json'))
        assert release['version']=='B.3-rc1.1' and release['registered']==65 and not release['latest_switched'],'RELEASE_SCOPE'
        assert release['source_manifest_sha256']==hashlib.sha256(archive.read('candidate/source-manifest.json')).hexdigest()==decision['source_manifest_sha256']==bundle['source_manifest_sha256'],'SOURCE_IDENTITY'
        assert decision['status']=='L3_REGISTRATION_APPROVED' and decision['review_bundle_sha256']==hashlib.sha256(archive.read('checks/registration-bundle.json')).hexdigest(),'DECISION'
        assert len(decision['entries'])==65 and all(r['status']=='REGISTERED' for r in decision['entries']),'REGISTRATION_SET'
        assert {r['public_name'] for r in decision['entries']}=={r['public_name'] for r in bundle['entries']} and sum(len(r['internal']) for r in bundle['entries'])==67,'INTERNAL_MAPPING'
        index=json.loads(archive.read('checks/originals-index.json'))
    records=[verify_original(pathlib.Path(originals)/(r['window']+'-originals.tar.gz'),r) for r in index['records']]
    assert {r['window'] for r in records}=={'a06','a08','a09','a10','a11','a12','a13'},'ORIGINAL_COVERAGE'
    return dict(status='BUNDLE_AND_ORIGINALS_VERIFIED',zip_sha256=expected,files=len(manifest),source_manifest_sha256=release['source_manifest_sha256'],registered=65,internal_recipes=67,originals=records,extracted=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('zip');p.add_argument('--sha256',required=True);p.add_argument('--originals',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    r=verify(a.zip,a.sha256,a.originals);pathlib.Path(a.output).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
