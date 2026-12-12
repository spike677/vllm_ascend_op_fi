"""Retire the three verified A5 offline containers and only this newly staged image."""
import json, hashlib, sys, shutil
from pathlib import Path
from image_stage import identity, remote, P, ROOT
from framework_image_extract import verify

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    image=identity('a5')
    key='v0.30.0.post2-a5-a163eeea83b5'
    pc=Path('D:/CodexArchives/framework-images')/key
    delta=json.loads((P/'post2-a5-vs-a3.json').read_bytes())
    assert delta['a5']['image_id']==image['config_id'] and delta['a5']['repo_digest']==image['arm64_manifest_digest']
    checks={}
    for run in ('s0-r1','s12-r1'):
        doc=json.loads((P/(key+'-'+run+('-pc' if run=='s0-r1' else '')+'.json')).read_bytes())
        assert doc['image_id']==image['config_id'] and doc['repo_digest']==image['arm64_manifest_digest']
        folder=pc/run
        if run=='s0-r1':
            assert sha(folder/'pc-transfer.tar.gz')==doc['transfer_sha256']
            c=verify(folder/'output/capture')
            assert c['status']=='PC_SHA_VERIFIED' and c['archive_sha256']==doc['archive_sha256']
        else:
            out=folder/'results/output'
            assert json.loads((out/'result.json').read_bytes())['status']=='PASSED'
            assert all(sha(out/n)==h for n,h in json.loads((out/'SHA256SUMS.json').read_bytes()).items())
            assert sha(folder/'pc-transfer.tar.gz')==doc['transfer_sha256']
        checks['framework-images/'+key+'/'+run+'/pc-transfer.tar.gz']=sha(folder/'pc-transfer.tar.gz')
    b=json.loads((P/'cann921-a5-s2.json').read_bytes())
    assert b['image_id']==image['config_id'] and b['status']=='COMPILE_AND_NO_DEVICE_CHECK_PASSED'
    d=ROOT/'.codex-tmp/weekend-cann921-a5-s2-r1'
    assert sha(d/'originals.tar.gz')==b['archive_sha256']
    folder=d/'originals/cann921-a5-s2-r1'
    assert all(sha(folder/n)==h for n,h in json.loads((folder/'SHA256SUMS.json').read_bytes()).items())
    out=pc/'cann921-a5-s2-r1.tar.gz'
    if not out.exists():shutil.copyfile(d/'originals.tar.gz',out)
    assert sha(out)==b['archive_sha256']
    checks['weekend-20261211/cann921-a5-s2-r1.tar.gz']=sha(out)
    code="""import json, hashlib, pathlib, subprocess as sp, shutil
root=pathlib.Path('/home/dcat-q38-full-20261201')
audit=root/'weekend-20261211/image-a5-1212'
image='sha256:d123d58e4d98e17afc477c3b9af7fee549d0f23c4de6ab070bb8cfa8ce657c1b'
digest='quay.nju.edu.cn/ascend/vllm-ascend@sha256:a163eeea83b58f0ceb35a7db17680af06941a54fbb4905ea0640ad46322d4226'
s=json.loads((audit/'state.json').read_bytes())
assert s['status']=='PULLED_VERIFIED' and s['new_image'] is True and s['expected_id']==image
assert image not in json.loads((audit/'before-image-ids.json').read_bytes())
row=json.loads(sp.check_output(['docker','image','inspect',image]))[0]
assert not row['RepoTags'] and row['RepoDigests']==[digest]
for path,h in checks.items():assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h
expected={'dcat-framework-a163eeea83b5-s0-r1','dcat-framework-check-a163eeea83b5-s12-r1','dcat-weekend-cann921-a5-s2-r1'}
ids=sp.check_output(['docker','ps','-aq','--filter','ancestor='+image],text=True).split()
assert len(ids)==3
containers=json.loads(sp.check_output(['docker','inspect',*ids]))
assert {r['Name'].lstrip('/') for r in containers}==expected
for r in containers:
 assert r['Image']==image and r['Config']['Labels'].get('owner')=='demoncat' and r['State']['Status']=='exited' and r['State']['ExitCode']==0
proof=dict(image=image,containers=[r['Id'] for r in containers],pc_archives=checks,free_before=shutil.disk_usage('/home').free)
(audit/'cleanup-precheck.json').write_text(json.dumps(proof,indent=2))
if not retire:
 print(json.dumps(proof))
 raise SystemExit
sp.run(['docker','rm',*proof['containers']],check=True,stdout=sp.PIPE)
sp.run(['docker','rmi',digest],check=True,stdout=sp.PIPE)
proof.update(free_after=shutil.disk_usage('/home').free,extraction_directories_retained=True)
(audit/'cleanup-result.json').write_text(json.dumps(proof,indent=2))
print(json.dumps(proof))"""
    result=json.loads(remote('retire='+repr(sys.argv[1:]==['--retire'])+'\nchecks='+repr(checks)+'\n'+code))
    if 'free_after' not in result:
        print(result);return
    (P/(key+'-cleanup.json')).write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(result['free_after'])
if __name__=='__main__':main()

