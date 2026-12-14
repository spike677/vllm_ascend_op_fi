"""Dedicated read-only run with the actual model and image from the retained installation."""
from v4_1214 import *
import io,zipfile
from multisite_1214 import wheel

RUN="""def run():
    def generate(key):
        x=call('/v1/completions',json.loads(Path('request.json').read_bytes()),600)
        save(key,x)
        assert len(x['choices'])==1 and len(x['choices'][0]['logprobs']['token_logprobs'])==4
        return x['choices']
    def probe(stage):
        assert not call('/is_paused')['is_paused']
        assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
        rows=call('/collective_rpc',dict(method='census14',args=[stage],timeout=360),400)['results']
        save('census14-'+stage,rows)
        assert all('error' not in w for w in rows),str([r.get('error') for r in rows])
        assert call('/resume',{})['status']=='resumed'
        return rows
    generate('warm')
    base=generate('base')
    repeat=generate('repeat')
    ids=probe('start')
    try:observed=generate('observed')
    finally:facts=probe('end')
    assert {(r['rank'],r['pid']) for r in ids}=={(r['rank'],r['pid']) for r in facts}
    assert all(r['detached'] and r['events'] and r['params'] for r in facts)
    after=generate('unbound')
    call('/health')
    comparison=dict(repeat=repeat==base,observed=base==observed,after=base==after)
    comparison['verdict']='UNSTABLE_BASELINE' if repeat!=base else ('EXACT' if base==observed==after else 'OBSERVATION_OR_RECOVERY_DRIFT')
    save('comparison',comparison)
    assert comparison['verdict']=='EXACT',comparison
"""

def overlay(sources):
    buf=io.BytesIO()
    info='dcat_discovery-0.1.dist-info/'
    with zipfile.ZipFile(buf,'w') as z:
        z.writestr(info+'RECORD','')
    return wheel(buf.getvalue(),{info+'METADATA':b'Metadata-Version: 2.1\nName: dcat-discovery\nVersion: 0.1\n',
        info+'WHEEL':b'Wheel-Version: 1.0\nGenerator: dcat\nRoot-Is-Purelib: true\nTag: py3-none-any\n',**sources})


def build(model,rev):
    assert model in ('q4','q38')
    q4=model=='q4'
    src=BASE/('dcat-blue-q4-1212-product-qsa-r1' if q4 else 'dcat-blue-1214-idle-extended-r4')
    for k,h in json.loads((src/'SHA256SUMS.json').read_bytes()).items():assert sha((src/k).read_bytes())==h
    name='dcat-blue-1214-'+model+'-'+rev
    cmd=[v.replace(src.name,name) for v in json.loads((src/'launch.json').read_bytes())]
    if q4 and rev not in ('survey-r1','survey-r2','survey-r3'):
        i=cmd.index('--gpu-memory-utilization')+1
        assert cmd[i]=='0.8'
        cmd[i]='0.7'
    if rev != 'survey-r1':
        cmd[cmd.index('dcat.task=daily-20261209')]='dcat.task=contracts-'+name
    cmd[cmd.index('--worker-extension-cls')+1]='dcatpfi_tools.discover_worker.Discovery'
    sh=(src/('launch.sh' if q4 else 'service.sh')).read_bytes().split(b'cd /tmp')[0]
    sh+=b"""python -m pip install --no-index --no-deps --no-compile /evidence/dcat_discovery*.whl
export DCAT_POSITION_ADMIN=discover
cd /tmp
exec python -P -m vllm.entrypoints.openai.api_server "$@"
"""
    request=(src/'request.json').read_bytes() if q4 else pack(json.loads((src/'idle-4-2.json').read_bytes())['request'])
    sources={p:(ROOT/p).read_bytes() for p in ('dcatpfi_tools/discover_worker.py','dcatpfi_tools/position_groups.py')}
    sources['dcatpfi_tools/position_paths.py']=(ROOT/'dcatpfi_tools/position_paths.py').read_bytes()
    sources['dcatpfi_tools/address_ranges.py']=(ROOT/'dcatpfi_tools/address_ranges.py').read_bytes()
    sources['dcatpfi_tools/position_products.py']=(ROOT/'dcatpfi_tools/position_products.py').read_bytes()
    pin=json.loads((src/'installed-identity.json').read_bytes())['source_manifest_sha256']
    files={'launch.sh':sh,'launch.json':pack(cmd),'run_window.py':controller(RUN),
           'validation.json':(src/'validation.json').read_bytes(),'request.json':request,
           'dcat_discovery-0.1-py3-none-any.whl':overlay(sources)}
    return name,files,pin
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
