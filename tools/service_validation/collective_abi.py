"""Device-free compatibility test for row 38. Never launch a collective or register a hook."""
import ctypes as ct
from hashlib import sha256
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

# Use the original source files in their standalone arithmetic-only build modes.
SOURCES = {
    'blue':('a630507b0d3de0007113bb5fafca771af8e40e6c13f6c425c392cc99e0f7d22a',127),
    'b3':('c3ffe10ccd34bbd7cf4a61d605aed975a0f2fb6bb298d0c0434dedbf265e3a5f',1),
}
REFERENCE='0d37f6122516a94bd8922a2dce4b3be255ab23899f52b30f7ecd7d75203c993b'
CASES={
    'zero': [0,0x8000,0,0x8000],
    'tie': [0x42fe,0xc2fe,0x3f00,0xbf00,0x3fc0,0xbfc0,0x4020,0xc020],
    'small': [0x3e20,0x3e81,0x3eac,0x3f80,0x3b80,0xbb80],
    'rank0': [0x3f80,0x3f00,0xbf80,0x3c80],
    'rank1': [0x4380,0x3f00,0xc380,0x3c80],
}


def check(value, code):
    if not value:
        raise RuntimeError('TP_SUM_'+code)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def symbol_info(fn):
    class DlInfo(ct.Structure):
        _fields_=[('name',ct.c_char_p),('base',ct.c_void_p),
                  ('symbol',ct.c_char_p),('at',ct.c_void_p)]
    desc=DlInfo()
    lookup=ct.CDLL(None).dladdr
    lookup.argtypes=(ct.c_void_p,ct.POINTER(DlInfo))
    lookup.restype=ct.c_int
    check(lookup(ct.cast(fn,ct.c_void_p),ct.byref(desc)) and desc.name,'SYMBOL_PROVIDER')
    path=Path(os.fsdecode(desc.name)).resolve(strict=True)
    return dict(path=str(path),sha256=digest(path),
                nearest=os.fsdecode(desc.symbol) if desc.symbol else None)


def identify(path, name):
    lib=ct.CDLL(str(path), mode=os.RTLD_LOCAL|os.RTLD_NOW)
    fn=getattr(lib,name)
    actual=symbol_info(fn)
    check(Path(actual['path'])==path.resolve(),'PROVIDER')
    notes=subprocess.check_output(['readelf','-n',str(path)],text=True)
    ids=re.findall(r'Build ID: ([0-9a-f]+)',notes)
    return dict(actual,requested=name,build_id=ids or None,called=False)


def arithmetic(directory, family, raw):
    source=directory/(family+'.cpp')
    source.write_bytes(raw)
    check(digest(source)==SOURCES[family][0], 'SOURCE')
    out=directory/(family+'.so')
    flags=['-std=c++17','-O2','-fno-fast-math','-fPIC','-shared',
           '-D'+family.upper()+'_QUANT_TEST_ONLY']
    command=['g++',*flags,source.name,'-o',out.name]
    subprocess.run(command,cwd=directory,check=True,timeout=75)
    exports=subprocess.check_output(['nm','-D','--defined-only',str(out)],text=True)
    check('HcclAllReduce' not in exports and '_hccl_arm' not in exports,'UNEXPECTED_ENTRY')
    lib=ct.CDLL(str(out),mode=os.RTLD_LOCAL|os.RTLD_NOW)
    symbol=family+'_quant_bf16'
    fn=getattr(lib,symbol)
    check(Path(symbol_info(fn)['path'])==out,'ARITHMETIC_PROVIDER')
    fn.restype=ct.c_int
    fn.argtypes=[ct.POINTER(ct.c_uint16),ct.c_uint64,ct.POINTER(ct.c_uint64),ct.POINTER(ct.c_float)]
    samples={}
    for name,bits in CASES.items():
        data=(ct.c_uint16*len(bits))(*bits)
        n=ct.c_uint64()
        scale=ct.c_float()
        check(fn(data,len(bits),ct.byref(n),ct.byref(scale))==0,'ARITHMETIC')
        check(n.value==sum(a!=b for a,b in zip(data,bits)), 'BIT_CHANGES')
        samples[name]=dict(output=list(data),step_f32=struct.pack('>f',scale.value).hex(),
                           changed_bits_count=n.value)
    for bits in [[0,0x7f80,0x3f80],[0x7fc0,0,0x3f80]]:
        data=(ct.c_uint16*len(bits))(*bits)
        check(fn(data,len(bits),ct.byref(n),ct.byref(scale))==2 and list(data)==bits,'NONFINITE')
    check(samples['zero']['output']==CASES['zero'], 'ZERO')
    return dict(command=command,elf=digest(out),source=digest(source),algorithm=family,
                symbol=symbol,divisor=SOURCES[family][1],samples=samples,
                reject_nonfinite=True,transport_compiled=False)


def main():
    import base64
    check(not list(Path('/dev').glob('davinci*')) and not os.environ.get('LD_PRELOAD')
          and not os.environ.get('DCAT_SERVICE_ENABLED'), 'NO_DEVICES')
    doc=json.load(sys.stdin)
    home=Path(os.environ.get('ASCEND_HOME_PATH') or '/usr/local/Ascend/ascend-toolkit/latest').resolve(strict=True)
    include=home/'include'
    env=metadata.distribution('torch-npu')
    with tempfile.TemporaryDirectory() as tmp:
        wd=Path(tmp).resolve()
        header=wd/'verify.cpp'
        header.write_text("""#include <acl/acl.h>
#include <hccl/hccl.h>
#include <type_traits>
#include <cstdint>
using Fn=HcclResult(*)(void*,void*,uint64_t,HcclDataType,HcclReduceOp,HcclComm,aclrtStream);
static_assert(std::is_same_v<decltype(&HcclAllReduce),Fn>);
static_assert(int(HCCL_DATA_TYPE_BFP16)==11 && int(HCCL_REDUCE_SUM)==0);
""")
        subprocess.run(['g++','-std=c++17','-fsyntax-only','-I'+str(include),str(header)],
                       check=True,timeout=55)
        builds={k:arithmetic(wd,k,base64.b64decode(doc[k],validate=True)) for k in SOURCES}
        check(builds['blue']['samples']['tie']!=builds['b3']['samples']['tie'],'AMBIGUOUS')
        libs={k:identify(home/'lib64'/k,sym) for k,sym in
              [('libascendcl.so','aclrtSynchronizeStream'),('libhccl.so','HcclAllReduce')]}
        result=dict(cann=str(home),torch_npu=env.version,headers={
            k:digest(include/k) for k in ('hccl/hccl.h','hccl/hccl_types.h','acl/acl.h')},
            abi_check=digest(header),libraries=libs,
            torch_npu_files={str(env.locate_file(k)):digest(env.locate_file(k)) for k in env.files
                             if k.name=='libtorch_npu.so' or k.name.startswith('_C.cpython-')},
            compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
            arithmetic=builds,devices_used=False,control=False,collective_invoked=False,
            qualification_granted=False,scope='headers, resolved providers and pure CPU arithmetic')
        print('COMM38 '+json.dumps(result,sort_keys=True))


if __name__=='__main__':
    main()
