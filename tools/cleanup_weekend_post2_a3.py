"""Delete only the two verified E captures and the new digest, retaining audit."""
import hashlib,json
from pathlib import Path
from framework_image_extract import verify
from prepare_ca66_v1_no_device import remote,ROOT

key='v0.30.0.post2-a3-a7ab08f1f7e8'
pc=Path('D:/CodexArchives/framework-images')/key
s0=verify(pc/'weekend-s0-r1/output/capture');assert s0['status']=='PC_SHA_VERIFIED'
s1=pc/'weekend-s1s2-r1';result=json.loads((s1/'results/output/result.json').read_bytes());assert result['status']=='PASSED'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in json.loads((s1/'results/output/SHA256SUMS.json').read_bytes()).items():assert sha(s1/'results/output'/n)==h
archives={n:sha(pc/n/'pc-transfer.tar.gz') for n in ('weekend-s0-r1','weekend-s1s2-r1')}
code=r'''
import pathlib,json,hashlib,subprocess,shutil,datetime
root=pathlib.Path('/home/dcat-q38-full-20261201/framework-images/v0.30.0.post2-a3-a7ab08f1f7e8')
audit=pathlib.Path('/home/dcat-q38-full-20261201/weekend-20261211/image-030post2-a3-r2')
image='sha256:c166fc9d54ac4445a75401cd8d18876a2f779dc0b910e69ac106177bb6c4c115'
digest='quay.nju.edu.cn/ascend/vllm-ascend@sha256:a7ab08f1f7e8c668f7a373789ba5de4476d37f68f95b26724a18b6eff768ce37'
s=json.loads((audit/'state.json').read_bytes());assert s['status']=='PULLED_VERIFIED' and s['new_image'] is True and s['expected_id']==image
row=json.loads(subprocess.check_output(['docker','image','inspect',image]))[0]
assert not row['RepoTags'] and row['RepoDigests']==[digest]
expected={'dcat-framework-a7ab08f1f7e8-weekend-s0-r1','dcat-framework-check-a7ab08f1f7e8-weekend-s1s2-r1'}
ids=subprocess.check_output(['docker','ps','-aq','--filter','ancestor='+image],text=True).split()
containers=json.loads(subprocess.check_output(['docker','inspect',*ids]));assert len(containers)==2
assert {r['Name'].lstrip('/') for r in containers}==expected
for r in containers:
 assert r['Image']==image and r['Config']['Labels'].get('owner')=='demoncat' and not r['State']['Running'] and r['State']['ExitCode']==0
paths=[]
for name,h in archives.items():
 p=root/name;resolved=p.resolve();assert not p.is_symlink() and resolved.parent==root.resolve() and resolved.name==name
 assert hashlib.sha256((p/'pc-transfer.tar.gz').read_bytes()).hexdigest()==h
 paths.append(resolved)
proof=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),image=image,containers=[r['Id'] for r in containers],paths=[str(p) for p in paths],archives=archives,pc_verified=True,free_before=shutil.disk_usage('/home').free)
(audit/'cleanup-precheck.json').write_text(json.dumps(proof,indent=2))
# All targets above are new E artifacts with verified independent PC copies.
subprocess.run(['docker','rm',*[r['Id'] for r in containers]],check=True,stdout=subprocess.PIPE)
subprocess.run(['docker','rmi',digest],check=True,stdout=subprocess.PIPE)
for p in paths:shutil.rmtree(p)
proof.update(status='E_NEW_ARTIFACTS_REMOVED',free_after=shutil.disk_usage('/home').free,old_data_touched=False)
(audit/'cleanup-result.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
'''
value=json.loads(remote('archives='+repr(archives)+'\n'+code))
p=ROOT/'docs/v1.1-20261206/entry-audit-20261207/plan-v1.4-proposal-20261211'/ (key+'-cleanup.json');p.write_text(json.dumps(value,indent=2)+'\n')
print(json.dumps(value))
