"""Native symbol checks in a disposable process; never arm a provider."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from .stack import sha256_file


HCCL_SYMBOLS=('b3_hccl_arm','b3_hccl_state','b3_hccl_buffer_bytes','b3_hccl_copy_quantized',
              'b3_hccl_error','b3_hccl_changed','b3_hccl_scale','b3_hccl_disarm')
POSTWRITE_SYMBOLS=('dcat_pw_abi','dcat_pw_open','dcat_pw_apply','dcat_pw_restore','dcat_pw_release',
                   'dcat_pw_live','dcat_pw_open_stream_v2','dcat_pw_copy_region_v2')
CHILD = """import ctypes,json,sys
lib=ctypes.CDLL(sys.argv[1])
print(json.dumps({'present':[s for s in sys.argv[2:] if hasattr(lib,s)],
                  'missing':[s for s in sys.argv[2:] if not hasattr(lib,s)]}))
"""


def probe_native(path, expected, symbols, *, timeout=15):
    p=Path(path)
    base=dict(path=str(p),expected_sha256=expected,qualification_granted=False,functions_called=False,
              actual_sha256=sha256_file(p),abi_execution_verified=False)
    if (not p.is_absolute() or not p.is_file() or not re.fullmatch('[0-9a-f]{64}',expected or '')
            or base['actual_sha256']!=expected):
        return dict(base,status='REJECTED_BEFORE_LOAD',reason='NATIVE_PATH_OR_SHA')
    if (not symbols or any(not isinstance(s,str) or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',s) for s in symbols)
            or not 0<timeout<=30):raise ValueError('V11_NATIVE_PROBE_FIELDS')
    try:
        r=subprocess.run([sys.executable,'-I','-c',CHILD,str(p),*symbols],capture_output=True,text=True,timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(base,status='UNKNOWN',reason='NATIVE_PROBE_TIMEOUT')
    if r.returncode!=0:
        return dict(base,status='NEEDS_ADAPTATION',reason='NATIVE_LOAD_OR_PROCESS_FAILED',
                    returncode=r.returncode,stderr=r.stderr[-4000:])
    try:result=json.loads(r.stdout)
    except ValueError:return dict(base,status='UNKNOWN',reason='NATIVE_PROBE_INVALID_OUTPUT')
    if sha256_file(p)!=expected:return dict(base,status='REJECTED',reason='NATIVE_BYTES_CHANGED')
    return dict(base,status='SYMBOLS_PRESENT' if not result['missing'] else 'NEEDS_ADAPTATION',**result)


def readonly_hccl():
    path=Path(os.environ.get('DCAT_B3_HCCL_LIBRARY',''));sha=os.environ.get('DCAT_B3_HCCL_SHA256','')
    if not path.is_absolute() or not path.is_file() or len(sha)!=64 or sha256_file(path)!=sha:
        raise ValueError('B3_HCCL_LIBRARY_SHA_REQUIRED')
    # Preserve the preload requirement without loading a library in this Worker.
    maps=Path('/proc/self/maps').read_text()
    if str(path.resolve()) not in maps and str(path) not in maps:
        raise ValueError('B3_NATIVE_HCCL_PRELOAD_REQUIRED')
    receipt=probe_native(path,sha,HCCL_SYMBOLS)
    if receipt['status']!='SYMBOLS_PRESENT':raise ValueError('V11_NATIVE_SYMBOL_PROBE:'+receipt['status'])
    return receipt
