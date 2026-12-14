"""Only the opt-in dispatch candidate; same prompt, scheduler and hardware as reference."""
from v4_1214 import *
def create(rev):
    key=rev.rsplit('-r',1)[0]
    assert key in ('reference','extended')
    candidate='p3-idle-1214-9' if int(rev.rsplit('-r',1)[1])>=3 else 'p3-idle-1214-7'
    if int(rev.rsplit('-r',1)[1])>=4:candidate='p3-idle-1214-10'
    orig=BASE/('dcat-blue-idle-1212-'+key+('-r1' if key=='reference' else '-r2'))
    name='dcat-blue-1214-idle-'+rev
    cmd=[s.replace(orig.name,name).replace('p3-core-idle-d-20261212',candidate)
         for s in json.loads((orig/'launch.json').read_bytes())]
    shell=(orig/'launch.sh').read_bytes()
    files={'latency.py':(D/'latency.py').read_bytes(),'p3_live_checks.py':(D.parent/'p3_live_checks.py').read_bytes()}
    pin=None
    if key=='reference':
        files['reference']=b'plain vLLM'
    else:
        pin='532354254d772a1dd0d8cb3b350520f959b6f1d1b0297021a454e9615d91f95e'
        if candidate.endswith('-9'):pin='3008e9fa1c174a1ee53c652a893d9031154f0384b2bb8ace7e69df27d2a5d345'
        if candidate.endswith('-10'):pin='67e3e20eb2009222d70aa65a224d2729d708d170f8479ba4c6f6b65940f26d14'
        path=ROOT/'.codex-tmp/contracts-candidates'/candidate
        assert sha((path/'source-manifest.json').read_bytes())==pin
        assert all(not r['exit_code'] for r in json.loads((path/'daily-install-r3.json').read_bytes()))
        files['validation.json']=(orig/'validation.json').read_bytes()
        shell=b'export DCAT_P3_ON_DEMAND=1\n'+shell
    files.update({'launch.sh':shell,'launch.json':pack(cmd),'run_window.py':controller("""def run():
    from latency import benchmark
    return benchmark(call,save,audit)
""")})
    return name,files,pin
if __name__=='__main__':launch(*create(sys.argv[1]))
