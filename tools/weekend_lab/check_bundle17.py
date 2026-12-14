"""Check the yellow checkout and preflight both blue input sets without launching."""
import ast,hashlib,sys
from increment_1214 import build,I
from v4_1214 import sha,OUT,BASE
sys.path[:0]=[str(I),str(I.parent/'yellow-kit')]
from rules17 import plan
def check():
    for folder in [I,I.parent/'yellow-kit']:
        manifest=(folder/'SHA256SUMS').read_bytes()
        listed={path:hexdigest for hexdigest,path in (s.split() for s in manifest.decode().splitlines())}
        assert set(listed)=={f.name for f in folder.iterdir() if f.is_file() and f.name!='SHA256SUMS'}
        for k,h in listed.items():
            raw=(folder/k).read_bytes()
            assert h==sha(raw)
            if k.endswith('.py'):compile(raw,k,'exec')
        print(folder.name,len(listed),sha(manifest))
    for m in ('v4','v41'):
        name,files=build(m,'increment-r2')
        cases,hash_=plan(m)
        assert sha(files[m+'.json'])==hash_
        assert all('.layers.' not in str(c['rule']) for c in cases)
        modules={f[:-3] for f in files if f.endswith('.py')}
        for py in I.glob('*.py'):
            if py.name in ('site17.py','test_increment.py'):continue
            assert files[py.name]==py.read_bytes()
            for node in ast.walk(ast.parse(files[py.name])):
                names=[v.name for v in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) else []
                for n in names:
                    if n.startswith(('trial_worker','position_')) or (I/(n+'.py')).exists():
                        assert n in modules,(py.name,n)
        assert {'trial_worker','trial_worker41','control','geometry'}<=modules
        print(m,len(cases),hash_)
if __name__=='__main__':check()
