"""Read the frozen interposer's actual symbol log and pre-HCCL private bytes."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import torch
from .foundation_binding import require
from .collective_reference import reference
from .native_region_probe import digest

LIBRARY_SHA='379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17'


def validate_log(rows,*,fault,count):
    phases=['quantized_before_real_hccl','entry','real_completed'] if fault else ['entry']
    require([r.get('phase') for r in rows]==phases,'NATIVE_HCCL_LOG_PHASES')
    require(all(r.get('symbol')=='HcclAllReduce' and r.get('result')==0
        and r.get('count')==count and r.get('state')==(2 if fault else 0) for r in rows),
        'NATIVE_HCCL_SYMBOL_COMPLETION')
    require(len({(r.get('pid'),r.get('order'),r.get('send')) for r in rows})==1,
        'NATIVE_HCCL_CALL_JOIN')
    require(type(rows[0].get('pid')) is int and rows[0]['pid']>0
        and type(rows[0].get('order')) is int and rows[0]['order']>0
        and isinstance(rows[0].get('send'),str) and int(rows[0]['send'],16)>0,
        'NATIVE_HCCL_CALL_IDENTITY')
    return rows


class Evidence:
    def __init__(self,native):
        self.native=native
        path=Path(os.environ.get('DCAT_B3_HCCL_LIBRARY',''))
        require(path.is_absolute() and path.is_file() and native.sha==LIBRARY_SHA
            and hashlib.sha256(path.read_bytes()).hexdigest()==LIBRARY_SHA,'NATIVE_HCCL_FROZEN_ELF')
        require(os.environ.get('DCAT_B3_HCCL_ENTRY_AUDIT')=='1','NATIVE_HCCL_ENTRY_AUDIT_REQUIRED')
        root=Path(os.environ.get('DCAT_B3_HCCL_AUDIT_DIR',''))
        require(root.is_absolute() and root.is_dir(),'NATIVE_HCCL_AUDIT_DIRECTORY')
        self.path=root/('hccl-%d.jsonl'%os.getpid());self.library=path
        require(native.audit()['state']==0 and native.audit()['buffer_bytes']==0,'NATIVE_HCCL_NOT_IDLE')

    def offset(self):return self.path.stat().st_size if self.path.exists() else 0

    def collect(self,offset,before,*,fault):
        # The profiler sees the Python return before Native.run resumes.
        # Join the same host task here too, before reading its completion log.
        if fault:self.native.await_completion()
        require(self.path.is_file() and self.path.stat().st_size>=offset,'NATIVE_HCCL_LOG_MISSING')
        with self.path.open('rb') as stream:
            stream.seek(offset);raw=stream.read((1<<20)+1)
        require(len(raw)<=1<<20,'NATIVE_HCCL_LOG_BUDGET')
        rows=validate_log([json.loads(line) for line in raw.splitlines()],fault=fault,count=before.numel())
        require(all(r['pid']==os.getpid() for r in rows),'NATIVE_HCCL_WRONG_PROCESS')
        proof=dict(log=rows,log_sha256=hashlib.sha256(raw).hexdigest(),library_sha256=self.native.sha,
            quantized_sha256=None,reference_sha256=None)
        if fault:
            require(self.native.lib.b3_hccl_state()==3 and self.native.lib.b3_hccl_error()==0,
                'NATIVE_HCCL_REAL_CALL_NOT_COMPLETED')
            quantized=torch.empty_like(before,device='cpu');size=quantized.numel()*quantized.element_size()
            copied=self.native.lib.b3_hccl_copy_quantized(ctypes.c_void_p(quantized.data_ptr()),size)
            require(copied==size,'NATIVE_HCCL_QUANTIZED_COPY_INCOMPLETE')
            expected=reference(before,'signed_zero')
            require(digest(quantized)==digest(expected),'NATIVE_HCCL_QUANTIZED_REFERENCE')
            proof.update(quantized_sha256=digest(quantized),reference_sha256=digest(expected),
                changed=int(self.native.lib.b3_hccl_changed()),scale=float(self.native.lib.b3_hccl_scale()))
        return proof

    def released(self):
        audit=self.native.audit()
        require(audit['state']==0 and audit['buffer_bytes']==0,'NATIVE_HCCL_DISARM_UNPROVEN')
        return audit
