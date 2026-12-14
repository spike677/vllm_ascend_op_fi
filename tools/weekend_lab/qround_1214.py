"""Same image, installed software and short fixture as qfollow-r3."""
from qkv_1214 import launch,sys,json,pack,D,BASE,sha
from qfollow_1214 import build as initial

def build(model,rev):
    assert rev.startswith('qround-')
    old,files,pin=initial(model,'qfollow-r3',[37])
    name=old.replace('qfollow-r3',rev)
    cmd=json.loads(files['launch.json'].replace(old.encode(),name.encode()))
    cmd[cmd.index('--port')+1]='19670'
    files['launch.json']=pack(cmd)
    assert sha(files['request.json'])==json.loads((BASE/old/'SHA256SUMS.json').read_bytes())['request.json']
    files['qround17.py']=(D/'qround17.py').read_bytes()
    s=files['qkv17.py'].decode()
    key="                if mode==31:nq,ns=q,ps/256"
    assert s.count(key)==1
    s=s.replace(key,"""                if mode==37:
                    from qround17 import floor_only
                    nq,skipped=floor_only(cache['source'],q,ps)
                    ns=ps
                    diff=nq.short()-q.short()
                    assert ((diff==0)|(diff==-1)).all().item()
                    record.update(scale_original=digest(ps),scale_passed=digest(ns),same_storage=ns is ps,
                                  native_mismatch_skipped=skipped,lowered=int((diff==-1).sum().item()),
                                  quantized=digest(q),used=digest(nq))
                elif mode==31:nq,ns=q,ps/256""")
    compile(s,'qkv17.py','exec')
    files['qkv17.py']=s.encode()
    return name,files,pin
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
