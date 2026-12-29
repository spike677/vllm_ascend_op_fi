"""Row38 B: exact operand lease at the entry, quantization only inside HCCL."""
import ctypes,hashlib,os
from pathlib import Path
import torch
from fault_injection.sites.collective38 import Collective38Site
from fault_injection.engines.collective_quant_error import quantize_dequantize,paired_output_error
from fault_injection.engines.region_lease import identity,exact,version
from fault_injection.sites.mla28 import fingerprint,require


class NativeCollective38Site(Collective38Site):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.native=None
    def install(self):
        path=Path(os.environ.get('BLUE_NATIVE_LIBRARY',''))
        expected=os.environ.get('BLUE_NATIVE_SHA256','')
        require(path.is_absolute() and path.is_file() and len(expected)==64 and hashlib.sha256(path.read_bytes()).hexdigest()==expected,'ROW38_NATIVE_LIBRARY_IDENTITY')
        self.library_path=str(path);self.library_sha256=expected
        self.native=ctypes.CDLL(str(path),mode=os.RTLD_NOLOAD|os.RTLD_LOCAL)
        self.native.blue_hccl_arm.argtypes=[ctypes.c_void_p,ctypes.c_uint64]
        self.native.blue_hccl_changed.restype=ctypes.c_uint64
        self.native.blue_hccl_buffer_bytes.restype=ctypes.c_uint64
        self.native.blue_hccl_scale.restype=ctypes.c_float
        self.native.blue_hccl_copy_quantized.argtypes=[ctypes.c_void_p,ctypes.c_uint64]
        self.native.blue_hccl_copy_quantized.restype=ctypes.c_uint64
        require(self.native.blue_hccl_state()==0 and self.native.blue_hccl_buffer_bytes()==0,'ROW38_NATIVE_ALREADY_ARMED')
        return super().install()

    def reduce(self,x):
        require(torch.is_tensor(x) and x.dtype==torch.bfloat16 and x.is_contiguous(),'ROW38_INPUT_LAYOUT_UNREVIEWED')
        require(len(self.runner.input_batch.req_ids)==1,'ROW38_SERIAL_REQUEST_REQUIRED')
        calls=self.forward_calls[-1];name=self.sites[0];ordinal=calls.get(name,0)+1;calls[name]=ordinal
        event=dict(site=name,request_ids=list(self.runner.input_batch.req_ids),forward=len(self.forward_calls),ordinal=ordinal,group=self.group,
            eligible=True,applied=False,changed=0,changed_elements=0,consumed=False,restored=False,failed=False,
            native_library_sha256=self.library_sha256,quantization_boundary='HcclAllReduce_D2H_HOST_INT8_H2D_REAL_HCCL')
        self.events.append(event)
        if not self.fault:return self.original(x)
        original_sha=fingerprint(x)
        require(self.native.blue_hccl_state()==0,'ROW38_NATIVE_SWITCH_NOT_OFF')
        reference=self.original(x.detach().clone()) if ordinal==1 else None
        operand=x.detach().clone();token=self.region_leases.acquire(operand)
        event['before_sha256']=fingerprint(operand)
        cpu_reference,metrics=quantize_dequantize(operand.detach().cpu())
        require(self.native.blue_hccl_arm(ctypes.c_void_p(operand.data_ptr()),operand.numel())==0,'ROW38_NATIVE_ARM_REFUSED')
        try:
            result=self.original(operand)
            self.region_leases.complete(self.region_leases.stream())
            require(self.native.blue_hccl_state()==3 and self.native.blue_hccl_error()==0,'ROW38_NATIVE_HIT_NOT_COMPLETED')
            raw=ctypes.create_string_buffer(operand.numel()*2)
            require(self.native.blue_hccl_copy_quantized(raw,len(raw))==len(raw),'ROW38_NATIVE_QUANTIZED_BYTES_UNAVAILABLE')
            native_values=torch.frombuffer(raw,dtype=torch.bfloat16).reshape(operand.shape)
            require(exact(native_values,cpu_reference),'ROW38_NATIVE_CPU_REFERENCE_MISMATCH')
            changed=int(self.native.blue_hccl_changed())
            require(changed==metrics['changed_elements'],'ROW38_NATIVE_CHANGED_COUNT_MISMATCH')
            event.update(applied=True,changed=int(changed>0),changed_elements=changed,quantization=metrics,
                native_scale=float(self.native.blue_hccl_scale()),native_reference_exact=True,
                argument_data_ptr=int(operand.data_ptr()),argument_sha256=fingerprint(native_values))
        except BaseException:event['failed']=True;raise
        finally:require(self.native.blue_hccl_disarm()==0,'ROW38_NATIVE_SWITCH_STILL_INFLIGHT')
        require(result is operand,'ROW38_BACKEND_INPLACE_CONTRACT_CHANGED')
        output=result.detach().clone();self.region_leases.complete(self.region_leases.stream())
        lease=self.region_leases._get(token)
        require(lease['tensor'] is operand and identity(operand)==lease['identity'] and exact(operand,output),'ROW38_BACKEND_OUTPUT_NOT_PROVEN')
        # The source-pinned in-place collective has legitimately replaced our
        # private operand. Acknowledge only this completed output before restore.
        lease.update(expected=output.detach().clone(),version=version(operand),written=True)
        self.region_leases.consumed(token)
        event.update(consumed=True,consumer_operator='HcclAllReduce',same_stream_completed=True,
            output_sha256=fingerprint(output),backend_input_output_alias=True,native_off_after_call=self.native.blue_hccl_state()==0 and self.native.blue_hccl_buffer_bytes()==0)
        if reference is not None:event['paired_reference']=paired_output_error(reference,output)
        self.region_leases.restore(token)
        event.update(restored=True,restored_sha256=fingerprint(operand),original_argument_unchanged=fingerprint(x)==original_sha,
            restore_target='PRIVATE_COLLECTIVE_OPERAND_RETURNED_OUTPUT_RETAINED')
        require(event['original_argument_unchanged'] and event['before_sha256']==event['restored_sha256'],'ROW38_INPUT_RESTORE_FAILED')
        return output

    def close(self):
        require(self.native is None or (self.native.blue_hccl_state()==0 and self.native.blue_hccl_buffer_bytes()==0),'ROW38_NATIVE_MUST_BE_OFF_BEFORE_CLOSE')
        super().close()
