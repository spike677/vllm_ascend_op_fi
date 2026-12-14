"""Preflight the original INT8 library in a container with no devices, no service."""
from v4_1214 import OUT,pack,remote,json,sha
from pathlib import Path
HOST='/home/dcat-q38-full-20261201/b2-screenshot-r2-20261205/release/native/libblue_hccl_quant.so'
ELF='e8180591ab91cf848b000636bda6b29e18bd2ebb9341b1dacc21a29573c90e11'
TARGET='/native/libblue_hccl_quant.so'
SYMS=['blue_hccl_'+k for k in ['arm','state','disarm','buffer_bytes','copy_quantized','changed','scale','error']]+['HcclAllReduce','blue_quant_bf16']
def config():
    abi=json.loads((OUT/'abi-q4.json').read_bytes())
    return dict(image=abi['image'],native=TARGET,sha256=ELF,hccl=abi['libhccl.so']['path'],hccl_sha256=abi['libhccl.so']['sha256'],symbols=SYMS)

def check():
    cfg=config()
    cmd=['docker','run','--network=none','--read-only','--cap-drop=ALL','--rm','--runtime','runc',
         '-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
         '-v',HOST+':'+TARGET+':ro','--entrypoint','python',cfg['image'],'-B','-c',"""import ctypes,hashlib,json,os,subprocess as sp,sys
from pathlib import Path
cfg=json.loads(sys.argv[1])
for name,key in [('native','sha256'),('hccl','hccl_sha256')]:
 assert hashlib.sha256(Path(cfg[name]).read_bytes()).hexdigest()==cfg[key]
assert not list(Path('/dev').glob('davinci*'))
env=dict(os.environ)
env['LD_PRELOAD']=cfg['native']+':'+cfg['hccl']
env['LD_LIBRARY_PATH']='/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:'+env.get('LD_LIBRARY_PATH','')
sp.run([sys.executable,'-B','-c',sys.argv[2],sys.argv[1]],env=env,check=True)
""", json.dumps(cfg),"""import ctypes as c,os,json,sys
cfg=json.loads(sys.argv[1])
hook=c.CDLL(cfg['native'],mode=os.RTLD_NOLOAD)
real=c.CDLL(cfg['hccl'],mode=os.RTLD_NOLOAD)
def addr(h):return c.cast(h.HcclAllReduce,c.c_void_p).value
assert addr(c.CDLL(None))==addr(hook)!=addr(real)
assert all(hasattr(hook,k) for k in cfg['symbols'])
assert hook.blue_hccl_state()==0 and hook.blue_hccl_buffer_bytes()==0
a=(c.c_uint16*5)(0x42fe,0xc2fe,0x3f00,0x3fc0,0x4000)
scale=c.c_float()
changed=c.c_uint64()
assert hook.blue_quant_bf16(a,c.c_uint64(len(a)),c.byref(changed),c.byref(scale))==0
assert scale.value==1 and list(a)==[0x42fe,0xc2fe,0,0x4000,0x4000] and changed.value==2
print('INT8_ABI_OK')
"""]
    s=remote("import subprocess as sp\nr=sp.run("+repr(cmd)+",capture_output=True,timeout=90)\nprint(r.returncode,r.stdout.decode(),r.stderr.decode()[-900:])")
    print(s)
    result,*messages=s.strip().splitlines()
    assert result=='0 INT8_ABI_OK'
    assert not any('cannot be preloaded' in v or 'ERROR:' in v for v in messages)
    path=OUT/'q4-hccl-int8-preflight17.json'
    path.write_bytes(pack(dict(**cfg,no_device=True,quant_fixture_passed=True,collective_executed=False,diagnostic=messages,
        tool_sha256=sha(Path(__file__).read_bytes()))))
if __name__=='__main__':check()
