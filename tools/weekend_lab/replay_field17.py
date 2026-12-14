"""Offline replay of the packaged control flow against original RPC and completion bytes."""
import hashlib,json,os,tempfile
from pathlib import Path
from pack_field17 import BASE,GROUPS,profile,sha

def check(group):
    pkg=profile(group)
    root=BASE/('dcat-blue-1214-q4-'+group)
    hashes=json.loads((root/'SHA256SUMS.json').read_bytes())
    def source(f):
        b=(root/f).read_bytes()
        assert sha(b)==hashes[f]
        return b
    def read(k):return json.loads(source(k+'.json'))
    original=source('qkv17.py')
    old=b"Path('/evidence/base0.json')"
    new=b"Path(f'/evidence/row-{int(mode)}/base0.json')"
    assert original.count(old)==1 and new not in original
    assert pkg['qkv17.py']==original.replace(old,new)
    results={}
    with tempfile.TemporaryDirectory() as tmp:
        cwd=Path.cwd()
        try:
            os.chdir(tmp)
            for f,b in pkg.items():Path(f).write_bytes(b)
            Path('installed-identity.json').write_bytes(source('installed-identity.json'))
            for n in GROUPS[group]:
                prefix=str(n)+'-'
                requests=['warm','base0','base1','base2']
                if n==6:requests+=['long-base0','long-base1','long-base2']
                cmds=['before','preflight']
                for stage in ['observe','inject']:
                    requests+=[prefix+stage,prefix+stage+'-health']
                    cmds+=[stage+'-arm',stage+'-close',stage+'-audit']
                saved={}
                def save(key,value):saved[key]=value
                def call(path,data=None,timeout=None):
                    if path=='/is_paused':return dict(is_paused=False)
                    if path=='/pause?mode=wait&clear_cache=false':return dict(status='paused')
                    if path=='/resume':return dict(status='resumed')
                    if path=='/health':return {}
                    if path=='/collective_rpc':
                        action,mode,owner,pin=data['args']
                        assert pin==sha(pkg['qkv17.py']) and n==mode and owner.startswith(root.name+'-'+prefix)
                        label=cmds.pop(0)
                        expected='audit' if label=='before' else label.split('-')[-1]
                        assert action==(label.split('-')[0] if expected=='arm' else expected)
                        return dict(results=read(prefix+label))
                    assert path in ('/v1/completions','/v1/chat/completions')
                    k=requests.pop(0)
                    assert data==read('long-request' if n==6 and not k.startswith(('base','warm')) else 'request')
                    return read(k+('-chat' if path.endswith('/chat/completions') else ''))
                env=dict(selected=n,name=root.name,call=call,save=save)
                exec(compile(pkg['series.py'],'series.py','exec'),env)
                env['run']()
                assert not requests and not cmds
                for stage in ['observe','inject']:
                    k=prefix+stage+'-comparison'
                    assert saved[k]['hit'] and json.loads(json.dumps(saved[k]))==read(k),k
                results[n]=dict(group=group,archive=sha((root/'SHA256SUMS.json').read_bytes()),driver=sha(pkg['series.py']))
        finally:os.chdir(cwd)
    return results

if __name__=='__main__':
    r={}
    for group in GROUPS:
        r.update(check(group))
        print(group,len(r))
