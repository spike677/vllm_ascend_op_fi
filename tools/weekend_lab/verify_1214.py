from v4_1214 import OUT,remote,sha
import json,subprocess,sys,zipfile
k=OUT/'yellow-kit'
def verify():
    for f in k.glob('*.py'):compile(f.read_bytes(),str(f),'exec')
    for f in k.glob('*.whl'):
        with zipfile.ZipFile(f) as z:assert not z.testzip()
    subprocess.run([sys.executable,'-B',str(k/'test_receipt.py')],check=True)
    cases=json.loads((OUT/'cpu-grid.json').read_bytes())
    assert len(cases['cases'])==24
    for f,h in cases['scripts'].items():assert sha((k/f).read_bytes())==h
    for m in ('v4','v41'):
        code=(k/f'start-{m}.sh').read_text()
        print(remote("s="+repr(code)+"\n"+"""import subprocess as sp
for mode in ('plain','tools'):
    args=sp.check_output(['bash','-c',s,'check',mode,'--print']).decode().strip('\\x00').split('\\x00')
    assert ('--worker-extension-cls' in args)==(mode=='tools')
    assert args[args.index('--tensor-parallel-size')+1]=='8' and '--enable-expert-parallel' in args
    print(mode,args[args.index('--port')+1],args[-1])
"""))
    files=sorted(f for f in k.iterdir() if f.is_file() and f.name!='SHA256SUMS')
    manifest=''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in files).encode()
    (k/'SHA256SUMS').write_bytes(manifest)
    print(len(files),sha(manifest))
if __name__=='__main__':verify()