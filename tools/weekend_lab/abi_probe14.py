"""No-device ABI inventory. Each dlopen runs in a disposable process."""
from pathlib import Path
import hashlib,os,json,subprocess as sp,sys,importlib.metadata as md

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def probe(path,names):
    c='import ctypes,sys,json;l=ctypes.CDLL(sys.argv[1]);print("SYMS="+json.dumps([s for s in sys.argv[2:] if not hasattr(l,s)]),flush=True)'
    try:
        r=sp.run([sys.executable,'-I','-c',c,str(path),*names],capture_output=True,text=True,timeout=25)
        missing=json.loads(r.stdout.split('SYMS=')[-1].splitlines()[0]) if not r.returncode else names
        return dict(path=str(path),sha256=sha(path),symbols=names,missing=missing,loaded=not r.returncode,
                    ok=not r.returncode and not missing,stderr=r.stderr[-600:])
    except Exception as e:return dict(ok=False,error=str(e))
def select(path,expected,source,symbols,home,build=False):
    if sha(path)!=expected:raise ValueError('NATIVE_SHA')
    existing=probe(path,symbols)
    result=dict(existing=existing,selected='existing' if existing['ok'] else None)
    if existing['ok'] and not build:return result
    out='/tmp/'+Path(source).stem+'.so'
    args=['g++','-std=c++17','-fPIC','-O2','-pthread','-shared',source,'-I'+str(home/'include'),
          '-L'+str(home/'lib64'),'-lascendcl','-ldl','-o',out]
    try:
        r=sp.run(args,capture_output=True,text=True,timeout=90)
        result.update(build=args,build_rc=r.returncode,stderr=r.stderr[-600:])
        if not r.returncode:
            result['rebuilt']=probe(out,symbols)
            if not existing['ok'] and result['rebuilt']['ok']:result['selected']='rebuilt'
    except Exception as e:result.update(error=str(e))
    return result

if __name__=='__main__':
    cfg=json.load(open('spec.json'))
    home=Path(os.environ.get('ASCEND_HOME_PATH') or '/usr/local/Ascend/ascend-toolkit/latest').resolve()
    t=md.distribution('torch_npu')
    info=dict(cann=str(home),torch_npu=t.version,torch_npu_abi={str(f):sha(t.locate_file(f)) for f in t.files
        if str(f).endswith('.so') and (str(f).startswith('torch_npu/_C.') or f.name=='libtorch_npu.so')},
        devices=[str(x) for x in Path('/dev').glob('davinci*')],qualification=False)
    assert not info['devices'] and info['torch_npu_abi']
    for lib,sym in [('libhccl.so','HcclAllReduce'),('libascendcl.so','aclrtSynchronizeStream')]:
        info[lib]=probe((home/'lib64'/lib).resolve(),[sym])
    for key,args in cfg.items():
        info[key]=select(*args,home,build=True)
        if not all(info[k]['ok'] for k in ['libascendcl.so','libhccl.so']):
            info[key].update(selected=None,reason='CANN_OR_HCCL_ABI')
    print('RESULT='+json.dumps(info))
