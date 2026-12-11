"""Remove only SHA-verified successful capture outputs; retain image and receipts."""
import hashlib,json,re
from pathlib import Path
import sys
from prepare_ca66_v1_no_device import ROOT,remote
from framework_image_extract import verify

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main(key,attempt):
    assert re.fullmatch(r'v[0-9a-z.-]+-[0-9a-f]{12}',key) and re.fullmatch('[a-z0-9-]+',attempt)
    pc=Path('D:/CodexArchives/framework-images')/key/attempt
    archive=pc/'pc-transfer.tar.gz';archive_sha=sha(archive)
    if (pc/'output/capture').is_dir():
        check=json.loads((pc/'pc-verification.json').read_bytes())
        assert archive_sha==check['transfer_sha256']
        verify(pc/'output/capture');target='output';container='dcat-framework-'+key.rsplit('-',1)[1]+'-'+attempt
    else:
        output=pc/'results/output'
        for n,h in json.loads((output/'SHA256SUMS.json').read_bytes()).items():assert sha(output/n)==h,n
        assert json.loads((output/'result.json').read_bytes())['status']=='PASSED'
        check=json.loads((ROOT/'docs/v1.1-20261206/entry-audit-20261207/plan-v1.4-proposal-20261211'/(key+'-'+attempt+'.json')).read_bytes())
        assert archive_sha==check['transfer_sha256']
        target='results';container='dcat-framework-check-'+key.rsplit('-',1)[1]+'-'+attempt
    base='/home/dcat-q38-full-20261201/framework-images/'+key+'/'+attempt
    code='import pathlib,hashlib,shutil,json,subprocess,datetime\n'
    code+='base=pathlib.Path('+repr(base)+');assert base.resolve()==base and not base.is_symlink()\n'
    code+='archive=base/"pc-transfer.tar.gz";assert hashlib.sha256(archive.read_bytes()).hexdigest()=='+repr(archive_sha)+'\n'
    code+='target=base/'+repr(target)+';assert target.resolve().parent==base and not target.is_symlink()\n'
    code+='container='+repr(container)+'\n'
    code+='row=json.loads(subprocess.check_output(["docker","inspect",container]))[0];assert not row["State"]["Running"]\n'
    code+='before=shutil.disk_usage("/home").free;size=sum(p.stat().st_size for p in target.rglob("*") if p.is_file())+archive.stat().st_size\n'
    code+='shutil.rmtree(target);archive.unlink();subprocess.run(["docker","rm",container],check=True,stdout=subprocess.PIPE)\n'
    code+='result=dict(status="VERIFIED_OUTPUTS_REMOVED",paths=[str(target),str(archive)],logical_bytes_removed=size,pc_archive='+repr(str(archive))+',pc_sha256='+repr(archive_sha)+',image_removed=False,home_free_before=before,home_free_after=shutil.disk_usage("/home").free,at=datetime.datetime.now(datetime.timezone.utc).isoformat())\n'
    code+='(base/"cleanup.json").write_text(json.dumps(result,indent=2));print(json.dumps(result))\n'
    result=json.loads(remote(code))
    (pc/'cleanup.json').write_text(json.dumps(result,indent=2)+'\n')
    out=ROOT/'docs/v1.1-20261206/entry-audit-20261207/plan-v1.4-proposal-20261211'/(key+'-'+attempt+'-cleanup.json')
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main(*sys.argv[1:])
