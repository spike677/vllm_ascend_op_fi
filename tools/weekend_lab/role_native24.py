"""S2. No-device registration check or read-only library mapping for this service."""
import hashlib
import importlib
from importlib import metadata
import json
from pathlib import Path
import re
import shutil
import subprocess


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def elf(path):
    path=path.resolve(strict=True)
    facts=dict(path=str(path),sha256=digest(path),build_id=None,needed=None)
    if shutil.which('readelf'):
        p=subprocess.run(['readelf','-d','-n',str(path)],capture_output=True,text=True,check=True)
        m=re.search(r'Build ID: ([a-f0-9]+)',p.stdout)
        facts.update(build_id=m[1] if m else None,
                     needed=re.findall(r'\(NEEDED\).*?\[(.*?)\]',p.stdout))
    return facts


def relevant(path):
    return re.fullmatch(r'(?:vllm_ascend_C|_C|libvllm_ascend_kernels|lib(?:cust_opapi|torch_npu|opapi|ascendcl|hccl|fla_npu_stable)'
                        r'|inplace_partial_rotary_mul|partial_rotary_mul_quant|lightning_indexer'
                        r'|(?:npu_)?generic_block_sparse_attention(?:_out)?|gbsa|npu_sparse_flash_mla|npu_rms_norm|scatter_cache_sk)'
                        r'(?:\.cpython-\d+[-a-zA-Z0-9_]*)?\.so(?:\.\d+)*',path.name) and (
               not path.name.startswith('_C.') or 'torch_npu' in path.parts)


def logged_sources(log):
    # Link to logged JIT inputs only. Never infer that a loaded op was dispatched.
    result={}
    for stem,group in [('inplace_partial_rotary_mul','posembedding'),
                       ('partial_rotary_mul_quant','posembedding'),('lightning_indexer','attention')]:
        path=Path('/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/cann_ops_transformer/csrc')
        source=path/group/(stem+'.cpp')
        compile_lines=[s for s in log.splitlines() if ' -c '+str(source)+' -o '+stem+'.o' in s]
        link=[s for s in log.splitlines() if ' '+stem+'.o -shared ' in s and s.rstrip().endswith(' -o '+stem+'.so')]
        if not compile_lines or not link:
            continue
        target=source.resolve(strict=True)
        if not target.is_relative_to('/usr/local/Ascend') or not target.is_file():
            raise RuntimeError('UNRECOGNIZED_SOURCE')
        result[stem]=dict(input=str(source),resolved=str(target),source=digest(target),
                          compile_lines=[hashlib.sha256(s.encode()).hexdigest() for s in compile_lines],
                          link_lines=[hashlib.sha256(s.encode()).hexdigest() for s in link])
    return result


def worker_pids(log, *, members=None, ep_members=None):
    """Map local TP ordinal to the declared global member. Only one local MP group."""
    legacy=members is None
    tp=(0,1) if legacy else tuple(members)
    if (len(tp) not in (2,8) or any(type(v) is not int or v<0 for v in tp)
            or len(set(tp))!=len(tp)):
        raise RuntimeError('TP_MEMBERSHIP')
    found=set(re.findall(r'\(Worker_TP(\d+)(?:_EP(\d+))? pid=(\d+)\)',log))
    ep=tuple(ep_members or ())
    if legacy and ep_members is None and any(e for _,e,_ in found):
        ep=tp
    if ep and (len(ep)!=len(tp) or any(type(v) is not int for v in ep) or set(ep)!=set(tp)):
        raise RuntimeError('EP_MEMBERSHIP')
    # A missing worker must not shrink the expected group. Fail on a restarted PID too.
    expected={(str(i),str(ep.index(r)) if ep else '') for i,r in enumerate(tp)}
    if (len(found)!=len(tp) or {(i,e) for i,e,_ in found}!=expected or
            len(set(int(pid) for _,_,pid in found))!=len(tp) or
            any(int(pid)<=1 for _,_,pid in found)):
        raise RuntimeError('TP%d_LOG'%len(tp))
    return {tp[int(i)]:int(pid) for i,_,pid in found}


def mapped(*,members=None,ep_members=None):
    # Only the Worker PIDs named by this isolated container's vLLM log are inspected.
    folder=Path('/evidence')
    log=(folder/'trial.log').read_text(errors='replace')
    jobs=worker_pids(log,members=members,ep_members=ep_members)
    files={}
    ranks=[]
    for rank,pid in sorted(jobs.items()):
        proc=Path('/proc')/str(pid)
        start=(proc/'stat').read_text().rsplit(')',1)[-1].split()[19]
        seen=set()
        for line in (proc/'maps').read_text().splitlines():
            parts=line.split(None,5)
            if len(parts)!=6 or not parts[5].startswith('/'):
                continue
            path=Path(parts[5])
            if not relevant(path):
                continue
            path=path.resolve(strict=True)
            if path.stat().st_ino!=int(parts[4]):
                raise RuntimeError('LIBRARY_REPLACED')
            if str(path) not in files:
                files[str(path)]=elf(path)
            seen.add(str(path))
        if not seen or (proc/'stat').read_text().rsplit(')',1)[-1].split()[19]!=start:
            raise RuntimeError('WORKER_MAP')
        ranks.append(dict(rank=rank,pid=pid,libraries=sorted(seen)))
    build=json.loads(Path('/trial/build.json').read_bytes())
    print('MAPPED24 '+json.dumps(dict(image=json.loads((folder/'begin.json').read_bytes())['image'],
        level='S2',libraries=files,ranks=ranks,wheel=build['sha256'],jit=logged_sources(log),
        **(dict(tp=list(members),ep=list(ep_members or ())) if members is not None else {}),
        scope='worker mappings and logged JIT inputs only',
        source_binary_equivalence_proven=False,actual_operator_execution=False,qualification_granted=False)))


def isolated():
    """Inspect binary identity even when a vendor constructor exits before registration."""
    if list(Path('/dev').glob('davinci*')) or Path('/dev/devmm_svm').exists():
        raise RuntimeError('DEVICE')
    import importlib.util
    import sys
    from fault_injection.b3 import service_text,service_v41_rotary
    software={m.__name__:digest(Path(m.__file__)) for m in (service_text,service_v41_rotary)}
    root=Path(importlib.util.find_spec('vllm_ascend').origin).resolve().parent
    binaries=sorted(root.glob('vllm_ascend_C*.so'))+[root/'libvllm_ascend_kernels.so']
    if len(binaries)!=2 or not all(p.is_file() for p in binaries):
        raise RuntimeError('EXTENSION_PATH')
    files=[elf(p) for p in binaries]
    proc=subprocess.run([sys.executable,'-B','-P',__file__,'load'],timeout=220,capture_output=True)
    messages=proc.stdout.splitlines()
    completed=[json.loads(s[9:]) for s in messages if s.startswith(b'NATIVE24 ')]
    facts=dict(level='S2',software=software,libraries=files,exit_code=proc.returncode,
               source_binary_equivalence_proven=False,devices_used=False,
               actual_operator_execution=False,qualification_granted=False,
               import_started=any(s.startswith(b'ELF24 ') for s in messages),
               import_returned=b'IMPORTED24' in messages,
               stderr_sha256=hashlib.sha256(proc.stderr).hexdigest(),
               stderr_markers=[s.decode(errors='replace')[:150] for s in proc.stderr.splitlines()
                               if b'what():' in s or b'Fatal Python error' in s or b'Error:' in s][-3:],
               loaded=bool(proc.returncode==0 and completed))
    if facts['loaded']:
        facts['runtime'],=completed
    sys.stderr.buffer.write(proc.stderr)
    print('NATIVE24 '+json.dumps(facts),flush=True)


def main():
    if list(Path('/dev').glob('davinci*')):
        raise RuntimeError('DEVICE')
    import torch
    import torch_npu
    import vllm_ascend.utils as utils
    from fault_injection.b3 import service_text,service_v41_rotary
    # Mimic the extension import and registration. No mock HardwareProfile and no dispatch.
    utils.bootstrap_custom_op_env()
    spec=importlib.util.find_spec('vllm_ascend.vllm_ascend_C')
    print('ELF24 '+json.dumps(elf(Path(spec.origin))),flush=True)
    extension=importlib.import_module('vllm_ascend.vllm_ascend_C')
    print('IMPORTED24',flush=True)
    libraries={'vendor':elf(Path(extension.__file__)),'torch_npu':elf(Path(torch_npu._C.__file__))}
    maps={Path(x.split(None,5)[-1]).resolve() for x in Path('/proc/self/maps').read_text().splitlines()
          if len(x.split(None,5))==6 and x.split(None,5)[5].startswith('/')}
    if not all(Path(f['path']) in maps for f in libraries.values()):
        raise RuntimeError('DLOPEN')
    for path in sorted(maps):
        if path.is_file() and re.fullmatch(r'lib(cust_opapi|torch_npu|opapi|ascendcl)\.so(\.\d+)*',path.name):
            libraries[str(path)]=elf(path)
    schemas={}
    for namespace,ops in (('_C_ascend',('inplace_partial_rotary_mul','npu_sparse_flash_mla')),
                          ('npu',('npu_rms_norm','npu_rotary_mul','npu_dynamic_quant','npu_quant_matmul'))):
        for op in ops:
            f=getattr(getattr(torch.ops,namespace),op,None)
            schemas[namespace+'.'+op]=str(f.default._schema) if f is not None and hasattr(f,'default') else None
    software={m.__name__:digest(Path(m.__file__)) for m in (service_text,service_v41_rotary)}
    print('NATIVE24 '+json.dumps(dict(level='S2',software=software,libraries=libraries,
          schemas=schemas,torch_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI),
          versions={k:metadata.version(k) for k in ('torch','torch-npu','vllm','vllm-ascend','demoncatpfi')},
          source_binary_equivalence_proven=False,devices_used=False,
          actual_operator_execution=False,qualification_granted=False)))


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['mapped']:
        mapped()
    elif len(sys.argv)==3 and sys.argv[1]=='mapped-group':
        group=json.loads(sys.argv[2])
        if set(group)!={'tp','ep'} or not all(isinstance(g,list) for g in group.values()):
            raise ValueError('GROUP')
        mapped(members=group['tp'],ep_members=group['ep'])
    elif sys.argv[1:]==['load']:
        main()
    elif len(sys.argv)==1:
        isolated()
    else:
        raise ValueError('USAGE')
