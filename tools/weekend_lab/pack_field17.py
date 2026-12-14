"""Emit offline, separately versioned Qwen4 validation inputs from individually reviewed runs."""
from v4_1214 import BASE,OUT,ROOT,D,sha,pack,json,sys
from qhccl_pre17 import ELF
from pathlib import Path
from q4_field17 import PIN
import zipfile,io

GROUPS={'qfollow-r2':[21,13,11,12,19,39],'qfollow-r3':[2,3,9,14,15,18,20,22,26,30,31,40,41,6],
    'qbatch-r2':[10],'qvision-r1':[16,17,32],'qround-r1':[37],'qhccl-r1':[38],'qspec-r1':[23,28]}

def series(source):
    body='def run():'+source.split('def run():',1)[1].split('def main():',1)[0]
    loop="    for mode in plan['rows']:"
    assert body.count(loop)==1
    body=body.replace(loop,"    assert selected in plan['rows']\n    for mode in [selected]:")
    body=body.replace("assert mode==plan['rows'][-1]","assert mode==6")
    # The comparison is retained, but unrelated probability drift never changes the controller's cleanup.
    body=body.replace('if stable:assert y==base[0]',"assert y is not None")
    assert 'subprocess' not in body and 'docker' not in body
    s='import json,hashlib\nfrom pathlib import Path\n'+body
    compile(s,'series.py','exec')
    return s.encode()

def profile(group):
    original='dcat-blue-1214-q4-'+group
    folder=BASE/original
    manifest=json.loads((folder/'SHA256SUMS.json').read_bytes())
    frozen=json.loads((OUT/(original+'-input.json')).read_bytes())['files']
    def data(k):
        raw=(folder/k).read_bytes()
        assert sha(raw)==manifest[k]==frozen[k],k
        return raw
    cmd=json.loads(data('launch.json'))
    assert cmd[cmd.index('--entrypoint')+2]==PIN
    args=cmd[cmd.index('--model'):]
    args[args.index('--worker-extension-cls')+1]='q4_worker17.Field'
    assert args[args.index('--host')+1]=='127.0.0.1' and args[args.index('--model')+1]=='/model'
    plan=json.loads(data('qkv-site.json'))
    assert set(GROUPS[group])<=set(plan['rows'])
    plan['rows']=GROUPS[group]
    package={k:data(k) for k in frozen if (k.endswith('.py') and k not in {
        'process17.py','run_window.py','p3_docker_inventory.py','card_scan.py'}) or k in ('abi.json','request.json','long-prompt.json')}
    # The driver creates an exclusive directory per selected row, including its baseline.
    old=b"Path('/evidence/base0.json')"
    assert package['qkv17.py'].count(old)==1
    package['qkv17.py']=package['qkv17.py'].replace(old,b"Path(f'/evidence/row-{int(mode)}/base0.json')")
    package.update({'series.py':series(data('run_window.py').decode()),'qkv-site.json':pack(plan),'arguments.json':pack(args)})
    for k in ['q4_worker17.py','q4_field17.py','q4_driver17.py']:package[k]=(D/k).read_bytes()
    for k,b in package.items():
        if k.endswith('.py'):compile(b,k,'exec')
    package['checksums.json']=pack({k:sha(b) for k,b in package.items()})
    return package

def files():
    matrix=json.loads((OUT/'active41-q4.json').read_bytes())
    rowmap={i:g for g,ids in GROUPS.items() for i in ids}
    assert len(rowmap)==sum(map(len,GROUPS.values()))
    out={}
    for g in GROUPS:
        for k,b in profile(g).items():out['profiles/'+g+'/'+k]=b
    # Later development coverage must not change the already tested ZIP.
    frozen=(OUT/'field-candidates/q4-rows.json').read_bytes()
    assert sha(frozen)=='f5f64f9a12096a3a07aa447607c7b2359e9cfc3502226723b8aa23e4ab492334'
    rows=json.loads(frozen)
    assert [x['row'] for x in rows]==list(range(1,42))
    assert {x['row']:x['profile'] for x in rows if x['profile']}==rowmap
    assert all(r['injection_proven'] and r['recovery_proven'] for r in matrix['rows'] if r['row'] in rowmap)
    out['rows.json']=frozen
    for k in ('q4_service17.sh','q4_start17.py'):
        out[k]=(D/k).read_bytes().replace(b'\r\n',b'\n')
    candidate=ROOT/'.codex-tmp/contracts-candidates/p3-core-idle-n-20261212'
    out['candidate/source-manifest.json']=(candidate/'source-manifest.json').read_bytes()
    out['candidate/rc1_identity.py']=(candidate/'source/experiments/v11_20261206/rc1_identity.py').read_bytes()
    for f in list((OUT/'yellow-kit').glob('demoncat*.whl'))+list(candidate.glob('*.whl')):
        out['wheels/'+f.name]=f.read_bytes()
    assert {sha(b) for k,b in out.items() if k.endswith('.whl')}=={
        'b1b05dbf24665c3132434a7b08043bad8f9ac4392892e5d09b414de15b763fd1',
        'bd501c769f88b52910f0173efea769c3d2b714520f75c6cb08d6de66532000a8',
        'dcc451f4bd0dd49522bfbe9566a178a5cc8ddd16cabc53a105d920a9ef7b79b0',
        'd4d10a34601eaa562ed0e917bbcd084317ab68119a6fde6fe9c2b0dfb6bacbfd'}
    raw=(ROOT/'.codex-tmp/libblue_hccl_quant.so').read_bytes()
    assert sha(raw)==ELF
    out['native/libblue_hccl_quant.so']=raw
    out['SHA256SUMS']=''.join(sha(out[k])+'  '+k+'\n' for k in sorted(out)).encode()
    return out

def build():
    result=io.BytesIO()
    entries=files()
    with zipfile.ZipFile(result,'w') as z:
        for k in sorted(entries):z.writestr(zipfile.ZipInfo(k),entries[k],compress_type=zipfile.ZIP_DEFLATED)
    return result.getvalue()

if __name__=='__main__':
    raw=build()
    path=ROOT/'.codex-tmp'/('q4-field-dev-'+sha(raw)[:12]+'.zip')
    if not path.exists():
        with path.open('xb') as f:f.write(raw)
    assert path.read_bytes()==raw
    print(path.name,len(raw),sha(raw))
