"""Resolve declared native libraries in a networkless, device-free image."""
import ctypes,hashlib,json,pathlib,re,subprocess,sys

def digest(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def run(root):
    root=pathlib.Path(root);plan=json.loads((root/'plan.json').read_bytes())
    if list(pathlib.Path('/dev').glob('davinci*')) or pathlib.Path('/dev/devmm_svm').exists():
        raise ValueError('NATIVE_CHECK_REQUIRES_NO_DEVICES')
    rows=[]
    for name,spec in plan['libraries'].items():
        file=root/name
        if pathlib.Path(name).name!=name or digest(file)!=spec['sha256']:raise ValueError('NATIVE_BYTES_MISMATCH')
        raw=file.read_bytes()
        if raw[:6]!=b'\x7fELF\x02\x01' or int.from_bytes(raw[18:20],'little')!=183:
            raise ValueError('AARCH64_ELF64_REQUIRED')
        commands={}
        for key,args in (('elf_header',['readelf','-h',str(file)]),('dynamic',['readelf','-d',str(file)]),
                         ('symbols',['nm','-D','--defined-only',str(file)]),('dependencies',['ldd',str(file)])):
            result=subprocess.run(args,capture_output=True,text=True,timeout=30)
            commands[key]=dict(args=args,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
            if result.returncode or 'not found' in result.stdout:raise ValueError('NATIVE_DEPENDENCY_UNRESOLVED:'+name)
        symbols={line.split()[-1] for line in commands['symbols']['stdout'].splitlines() if line.split()}
        if not set(spec['symbols'])<=symbols:raise ValueError('NATIVE_SYMBOL_MISSING:'+name)
        dependencies={}
        for line in commands['dependencies']['stdout'].splitlines():
            found=re.search(r'(?:=>\s*)?(/\S+)\s+\(',line)
            if found:
                path=pathlib.Path(found[1]);dependencies[str(path)]=dict(resolved=str(path.resolve()),sha256=digest(path))
        library=ctypes.CDLL(str(file))
        if not all(hasattr(library,s) for s in spec['symbols']):raise ValueError('DLSYM_FAILED')
        rows.append(dict(name=name,sha256=spec['sha256'],symbols=spec['symbols'],dependencies=dependencies,
                         commands=commands,functions_called=False))
    report=dict(status='NO_DEVICE_DEPENDENCIES_RESOLVED',plan_sha256=digest(root/'plan.json'),libraries=rows,
                npu_verified=False,functions_called=False,qualification_granted=False)
    (root/'dependencies.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='libraries'}))

if __name__=='__main__':run(sys.argv[1])
