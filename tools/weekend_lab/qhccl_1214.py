"""Dedicated row 38. Require pinned no-device proof before exposing the actual HCCL path."""
from qkv_1214 import build as initial,launch,sys,json,pack,D,sha,OUT
from qhccl_pre17 import config,HOST,TARGET
from qvision_1214 import replace

def build(model,rev):
    assert rev.startswith('qhccl-')
    old,files,pin=initial(model,'qroles-r5')
    name=old.replace('qroles-r5',rev)
    cfg=config()
    proof=json.loads((OUT/'q4-hccl-int8-preflight17.json').read_bytes())
    assert proof['no_device'] and proof['quant_fixture_passed'] and not proof['collective_executed']
    assert proof['tool_sha256']==sha((D/'qhccl_pre17.py').read_bytes())
    assert all(proof[k]==v for k,v in cfg.items())
    cmd=json.loads(files['launch.json'].replace(old.encode(),name.encode()))
    cmd[cmd.index('--port')+1]='19671'
    assert cfg['image'] in cmd and HOST.rsplit('/',1)[0]+':/native:ro' in cmd
    files['launch.json']=pack(cmd)
    plan=json.loads(files['qkv-site.json'])
    plan['rows']=[38]
    files['qkv-site.json']=pack(plan)
    files['qhccl17.py']=(D/'qhccl17.py').read_bytes()
    files['abi.json']=pack(cfg)
    start='exec python -P -m vllm.entrypoints.openai.api_server'
    # Only the disposable service process sees these two exact libraries.
    env=f"""echo '{cfg['sha256']}  {TARGET}' | sha256sum -c -
echo '{cfg['hccl_sha256']}  {cfg['hccl']}' | sha256sum -c -
export BLUE_HCCL_AUDIT_DIR=/evidence BLUE_HCCL_ENTRY_AUDIT=1
export LD_PRELOAD={TARGET}:{cfg['hccl']}
"""
    files['launch.sh']=replace(files['launch.sh'].decode(),start,env+start).encode()
    s=files['qkv17.py'].decode()
    s=replace(s,"            if action=='audit':return r","""            import qhccl17
            assert mode==38
            qhccl17.load()
            r.update(native_idle=True)
            if action=='audit':return r""")
    s=replace(s,"            r.update(site=site,weight=", """            site='@tp.all_reduce/HcclAllReduce'
            r.update(site=site,weight=""")
    s=replace(s,'            if mode==10:',"""            if mode==38:
                qhccl17.install(tp,ev,pins,action=='inject')
            elif mode==10:""")
    compile(s,'qkv17.py','exec')
    files['qkv17.py']=s.encode()
    return name,files,pin
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
