"""Reproducible no-device gate. Only local images, no server or model, no site approval."""
import ctypes
import hashlib
import importlib
import importlib.metadata as md
import io
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
import zipfile

PINS = {
    'q4': '0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7',
    'v41': 'a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c',
    'v4': '77aea90962507771cfaf5304c926ee3f3539907eb59d37edb560177e7e7b4033',
}
K = Path('/kit')
F = K/'increment'
B = K/'yellow-kit'

def check(v, msg):
    if not v:
        raise ValueError(msg)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def manifest(root):
    files = {}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h, name = line.split()
        p = root/name
        check(root in p.resolve().parents and name not in files and sha(p.read_bytes()) == h, name)
        files[name] = h
    check({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()} == set(files)|{'SHA256SUMS'}, 'inventory')
    return {'count': len(files), 'sha256': sha((root/'SHA256SUMS').read_bytes())}

def run(cmd, cwd='/tmp', timeout=150):
    p = sp.run(cmd, cwd=cwd, capture_output=True, timeout=timeout)
    check(p.returncode == 0, (cmd, p.stdout[-550:], p.stderr[-1600:]))
    return p.stdout

def decode(raw):
    rows = [line[len(b'CHECK18:'):] for line in raw.splitlines() if line.startswith(b'CHECK18:')]
    check(len(rows)==1,'gate result marker')
    return json.loads(rows[0])

def profile(path):
    sys.path[:0] = [str(path),str(K)]
    files = read(path/'checksums.json')
    check(all(Path(n).name == n and sha((path/n).read_bytes()) == h for n,h in files.items()),'profile checksums')
    import q4_worker17, q4_driver17, series, q4_start17
    check(callable(q4_start17.launch) and callable(q4_worker17.Field) and callable(q4_driver17.identity),'field entry')
    args = read(path/'arguments.json')
    plan = read(path/'qkv-site.json')
    check(all(args[args.index(k)+1] == v for k,v in {
        '--worker-extension-cls':'q4_worker17.Field', '--host':'127.0.0.1',
        '--max-num-seqs':'8' if 10 in plan['rows'] else '1','--tensor-parallel-size':'2',
        '--quantization':'ascend','--max-model-len':'8192'}.items()),'Q4 args')
    if (path/'manifest18.json').exists():
        import sitefacts18
        manifest=read(path/'manifest18.json')
        check(sorted(map(int,manifest))==sorted(plan['rows']),'profile manifest')
        for entry in manifest.values():
            check(len(entry['version'])==64 and entry['files'] and entry['site'],'contract')
    else:
        check(all(md.version(k)==v for k,v in plan['identity']['software'].items()), 'version drift')
    check(Path(q4_worker17.__file__).parent == path and Path(series.__file__).parent == path,'profile import drift')
    return dict(rows=plan['rows'], entry=args[args.index('--worker-extension-cls')+1],
                argv_sha256=sha((path/'arguments.json').read_bytes()), files=len(files))

def inside(m):
    check(not list(Path('/dev').glob('davinci*')) and not Path('/dev/devmm_svm').exists(),'NPU exposed')
    q = m=='q4'
    out = {'manifests': {f.name:manifest(f) for f in ([K] if q else [B,F])}}
    for p in K.rglob('*.py'):
        compile(p.read_bytes(),str(p),'exec')
    for p in K.rglob('*.sh'):
        run(['bash','-n',str(p)])
    w = K/'wheels' if q else B
    wheels = sorted(w.glob('*.whl'))
    check(len(wheels)==4, 'wheels')
    for group in ('demoncat','dcatpfi'):
        run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile','--force-reinstall',
             *[str(p) for p in wheels if p.name.startswith(group)]])
    out['wheels'] = {p.name:sha(p.read_bytes()) for p in wheels}
    out['installed'] = {}
    for dist in ['dcatpfi_b3_candidate','demoncat_worker_extension','demoncat_fault39_core','demoncatpfi']:
        d = md.distribution(dist)
        with zipfile.ZipFile(next(p for p in wheels if p.name.startswith(dist+'-'))) as z:
            py = [n for n in z.namelist() if n.endswith('.py') and '.data/' not in n]
            check(all(d.locate_file(n).read_bytes()==z.read(n) for n in py),'installed bytes: '+dist)
            out['installed'][dist] = [d.version,len(py)]
    modules = ('demoncat_fault39','demoncat.runtime.vllm_ascend.worker_extension','dcatpfi_tools',
               'torch','torch_npu','transformers','vllm','vllm_ascend')
    out['imports'] = {name:importlib.import_module(name).__file__ for name in modules}
    import torch
    out['op_schemas'] = {}
    for op in ('npu_dynamic_quant','npu_quant_matmul','npu_rms_norm','npu_add_rms_norm','npu_apply_rotary_pos_emb',
               'npu_rotary_mul','npu_moe_gating_top_k','npu_moe_init_routing_v2','npu_swiglu','npu_scatter_nd_update_',
               'npu_fused_infer_attention_score','npu_mla_prolog_v2','npu_moe_distribute_dispatch_v2','npu_moe_distribute_combine_v2'):
        fn = getattr(torch.ops.npu,op,None)
        out['op_schemas'][op] = [str(v) for v in fn._schemas.values()] if fn else []
    if q:
        profiles = {}
        for p in sorted((K/'profiles').iterdir()):
            result = run([sys.executable,'-P','-B',__file__,'profile',str(p)])
            profiles[p.name] = decode(result)
        inventory = read(K/'rows.json')
        check([r['row'] for r in inventory]==list(range(1,42)),'rows')
        rows = {r['row']:r['profile'] for r in inventory if r['profile']}
        check(all(i in profiles[p]['rows'] for i,p in rows.items()),'profile lookup')
        check({i for p in profiles.values() for i in p['rows']} == set(rows),'extra row')
        out.update(profiles=profiles, rows=rows)
        abi = read(K/'profiles/qhccl-r1/abi.json')
        check(abi['image']=='sha256:'+PINS[m], 'native pin')
        for f,h in [('hccl','hccl_sha256'),('native','sha256')]:
            check(sha(Path(abi[f]).read_bytes()) == abi[h],f)
        dll = ctypes.CDLL(abi['native'])
        check(all(getattr(dll,n) for n in abi['symbols']),'native symbols')
        lib = Path(abi['hccl'])
        out['shim_symbols'] = abi['symbols']
    else:
        sys.path[:0] = [str(F),str(B)]
        import stage, site17, rules17, increment_worker, run17
        trial = importlib.import_module('trial_worker41' if m=='v41' else 'trial_worker')
        check(all(callable(x) for x in [stage.launch,site17.main,trial.Probe,increment_worker.Extension,run17.run]),'DS entry')
        site17.check(F)
        site17.check(B)
        args = run(['bash','start-'+m+'.sh','tools','--print'],B).decode().rstrip('\0').split('\0')
        check(args[args.index('--tensor-parallel-size')+1]=='8' and '--enable-expert-parallel' in args,'TP/EP')
        cases,pin = rules17.plan(m)
        if m=='v41':
            for p in ('extra17','ds_cache17','routing_probe','qround17','pair_protocol17','pair_worker17',
                      'ds_dest17','ds_rope17','ds_row17','ds_mass17'):
                if (F/(p+'.py')).exists():
                    check(Path(importlib.import_module(p).__file__).parent==F,p)
            rows = read(F/'rows.json')
            check([r['row'] for r in rows]==list(range(1,42)), 'matrix')
            check({r['row']:r['variant'] for r in rows if r['variant']} ==
                  {c['row']:c['variant'] for c in cases},'variant drift')
        out.update(plan_sha256=pin,rows={r['row']:r['variant'] for r in cases},
                   base=args[args.index('--worker-extension-cls')+1],increment='increment_worker.Extension',
                   argv_sha256=sha(json.dumps(args).encode()))
        run([sys.executable,'-B',str(F/'test_increment.py')],F,timeout=220)
        out['controller_cpu8']='PASSED'
        lib = Path('/usr/local/Ascend/cann-9.2.1/aarch64-linux/lib64/libhccl.so')
    check(bool(ctypes.CDLL(str(lib)).HcclAllReduce),'HcclAllReduce')
    out.update(hccl={'file':str(lib),'sha256':sha(lib.read_bytes()),'HcclAllReduce':'dlsym', 'collective_called':False},
               status='PASSED', devices_used=False, qualification_granted=False,model_loaded=False)
    return out

def bundle(out):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for sub in ('yellow-kit','increment'):
            root=out/sub
            files=['SHA256SUMS']+[line.split()[1] for line in (root/'SHA256SUMS').read_text().splitlines()]
            for n in sorted(files):
                z.writestr(zipfile.ZipInfo(sub+'/'+n),(root/n).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()

def remote(m, zip_path, dest):
    pinned='sha256:'+PINS[m]
    raw=zip_path.read_bytes() if zip_path else bundle(dest.parent)
    code=Path(__file__).read_bytes()
    args=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','npu-dual']
    inspect=json.loads(sp.check_output(args+['docker image inspect '+pinned]))[0]
    check(inspect['Id']==pinned and inspect['Architecture']=='arm64','image ID')
    h=sha(raw)
    root='/home/dcat-q38-full-20261201/check18-'+h[:16]+'-'+sha(code)[:12]
    stage="""from pathlib import Path
import io,sys,shutil,hashlib,zipfile
root=Path(sys.argv[1])
if shutil.disk_usage('/home').free < 10*1024**3: raise RuntimeError('LOW_DISK')
raw=sys.stdin.buffer.read()
if hashlib.sha256(raw).hexdigest()!=sys.argv[2]:raise RuntimeError('TRANSFER')
root.mkdir(exist_ok=True)
if root.is_symlink():raise RuntimeError('LINK')
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 for name in z.namelist():
  p=root/name
  if '..' in Path(name).parts or root.resolve() not in p.resolve().parents: raise RuntimeError(name)
  p.parent.mkdir(exist_ok=True,parents=True)
  if not p.exists():
   with p.open('xb') as f: f.write(z.read(name))
  if p.read_bytes()!=z.read(name): raise RuntimeError(name)
"""
    payload=io.BytesIO()
    with zipfile.ZipFile(payload,'w') as z, zipfile.ZipFile(io.BytesIO(raw)) as src:
        check(len(set(src.namelist()))==len(src.namelist()),'duplicate member')
        for name in src.namelist():z.writestr('kit/'+name,src.read(name))
        z.writestr('gate.py',code)
    data=payload.getvalue()
    sp.run(args+[shlex.join(['python3','-c',stage,root,sha(data)])],input=data,check=True,timeout=180)
    cmd=['docker','run','--rm','--network=none','--runtime','runc','--cap-drop=ALL','--cpus=4','--memory=12g',
         '-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
         '-v',root+'/kit:/kit:ro','-v',root+'/gate.py:/gate.py:ro']
    if m=='q4':cmd+=['-v',root+'/kit/native:/native:ro']
    cmd+=['--entrypoint','bash',pinned,'-c',
          'cd /tmp && export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 && exec timeout 750 python -P -B /gate.py inside '+m]
    p=sp.run(args+[shlex.join(cmd)],capture_output=True,timeout=820)
    if p.returncode:
        sys.stderr.write(p.stderr.decode(errors='replace')[-1950:])
        raise SystemExit(p.returncode)
    result=decode(p.stdout)
    result.update(image_id=pinned,repo_digests=inspect['RepoDigests'],architecture='arm64',model=m,zip_sha256=h,
                  checker_sha256=sha(code),package=zip_path.name if zip_path else 'yellow-kit-v4-r3 (manifest repack)')
    dest.mkdir(exist_ok=True)
    path=dest/(m+'-nodevice-'+h[:12]+'.json')
    b=(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
    if path.exists() and path.read_bytes()!=b:
        path=dest/(path.stem+'-'+sha(b)[:12]+'.json')
    path.write_bytes(b)
    print(path.name,sha(b),len(result['rows']),result['status'])

if __name__=='__main__':
    if sys.argv[1]=='profile':
        print('CHECK18:'+json.dumps(profile(Path(sys.argv[2]))))
    elif sys.argv[1]=='inside':
        print('CHECK18:'+json.dumps(inside(sys.argv[2])))
    else:
        from v4_1214 import OUT
        remote(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else None,OUT/'review18')
