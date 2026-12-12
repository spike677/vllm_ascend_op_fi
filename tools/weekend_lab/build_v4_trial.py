"""Reproducible private V4 test kit. Neither a release nor an A3 qualification."""
import hashlib,sys,zipfile,json
from pathlib import Path

def sha(raw):return hashlib.sha256(raw).hexdigest()
def assemble(p,build,base,out):
    kit=p/'yellow-a3'
    names='start-v4.sh check-plain.py install-v4.sh check-installed.py check-stage.py start-extension-v4.sh validation.json control_v4.py trial_v4.py test_trial_v4.py test_control_v4.py collect-v4.py V4.md'.split()
    contents={n:(kit/n).read_bytes().replace(b'\r\n',b'\n') for n in names}
    contents['official-v4-forecast-r1.json']=(p/'official-v4-forecast-r1.json').read_bytes()
    forecast=json.loads(contents['official-v4-forecast-r1.json'])
    assert sha(contents['start-v4.sh'])==forecast['script_sha256']
    assert {r['internal_name'] for r in forecast['rows'] if r['state']=='EXPECTED_OPEN'}==set(json.loads(contents['validation.json'])['recipes'])
    expected={'bd501c769f88b52910f0173efea769c3d2b714520f75c6cb08d6de66532000a8',
              'dcc451f4bd0dd49522bfbe9566a178a5cc8ddd16cabc53a105d920a9ef7b79b0',
              'd4d10a34601eaa562ed0e917bbcd084317ab68119a6fde6fe9c2b0dfb6bacbfd'}
    wheels=list(base.glob('*.whl'))
    assert len(wheels)==3 and {sha(f.read_bytes()) for f in wheels}==expected
    for f in wheels:contents['base/'+f.name]=f.read_bytes()
    wheel,=build.glob('*.whl')
    assert sha(wheel.read_bytes())=='1a2e4980686198917a16eaf27a31b3280d6398a960a445ec106e0280bc97e245'
    contents['candidate/'+wheel.name]=wheel.read_bytes()
    contents['candidate/source-manifest.json']=(build/'source-manifest.json').read_bytes()
    assert forecast['implementation']==sha(contents['candidate/source-manifest.json'])
    key='experiments/v11_20261206/rc1_identity.py'
    raw=(build/'source'/key).read_bytes()
    assert sha(raw)==json.loads(contents['candidate/source-manifest.json'])[key]
    contents['candidate/rc1_identity.py']=raw
    contents['SHA256SUMS']=''.join(sha(data)+'  '+name+'\n' for name,data in sorted(contents.items())).encode()
    with zipfile.ZipFile(out,'x') as z:
        for name,raw in sorted(contents.items()):
            info=zipfile.ZipInfo(name,(2026,12,12,0,0,0))
            info.create_system=3
            info.external_attr=0o100644<<16
            z.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED)
    print(sha(out.read_bytes()),len(contents),out.stat().st_size)
if __name__=='__main__':assemble(*map(Path,sys.argv[1:]))
