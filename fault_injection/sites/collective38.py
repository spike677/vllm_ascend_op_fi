"""Row38 A: quantization error at the actual TP all-reduce entry.

The backend overwrites its private operand. Preserve its real returned result
before restoring that operand. Never restore into the caller's live activation.
"""
import hashlib
import json
import os
import sys
from pathlib import Path
import torch
from fault_injection.engines.collective_quant_error import quantize_dequantize, paired_output_error
from fault_injection.engines.region_lease import identity, exact, version
from fault_injection.sites.mla28 import fingerprint, require


class Collective38Site:
    def __init__(self,model,runner,*,fault,region_leases,mode='int8',target_layer=None):
        require(mode=='int8','ROW38_UNKNOWN_MODE')
        require(target_layer is None,'ROW38_TARGET_LAYER_UNREVIEWED')
        self.model=model;self.runner=runner;self.fault=fault;self.region_leases=region_leases
        self.events=[];self.sites=[];self.forward_calls=[];self.uncovered=[]
        self.hooks=[];self.aliases=[];self.active=False;self.original=None

    @property
    def pending(self):return self.region_leases.count()

    def enter(self,*unused):
        require(not self.active and not self.pending,'ROW38_FORWARD_OVERLAP')
        self.active=True;self.forward_calls.append({})

    def install(self):
        import vllm.distributed.communication_op as comm
        import vllm.distributed.parallel_state as ps
        import vllm.distributed.device_communicators.base_device_communicator as bc
        for mod,sha in [(ps,'ecfa5eeda697e9982591c93eca835fcc53463267c1c22110700819efcecee74f'),
                        (bc,'c4fafc71bbb3a7652ecdf425bf116e3a9ad203ba44baf005cbab5db88a8b8221')]:
            require(hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()==sha,'ROW38_TP_SOURCE_UNREVIEWED')
        group=ps.get_tp_group()
        require(group.world_size==2 and list(group.ranks)==[0,1],'ROW38_BLUE_TP2_GROUP_REQUIRED')
        self.original=comm.tensor_model_parallel_all_reduce
        require(self.original.__module__=='vllm.distributed.communication_op','ROW38_ENTRY_ALREADY_WRAPPED')
        self.group=dict(ranks=list(group.ranks),rank_in_group=group.rank_in_group,world_size=group.world_size)
        def wrapper(x):return self.reduce(x) if self.active else self.original(x)
        self.wrapper=wrapper
        for name,mod in list(sys.modules.items()):
            if not (name=='vllm' or name.startswith(('vllm.','vllm_ascend.'))) or mod is None:continue
            for attr,value in list(vars(mod).items()):
                if value is self.original:
                    self.aliases.append((mod,attr));setattr(mod,attr,wrapper)
        require(self.aliases,'ROW38_REAL_ENTRY_NOT_FOUND')
        self.sites=['tensor_model_parallel_all_reduce']
        self.hooks.append(self.model.register_forward_pre_hook(self.enter))
        return self.sites

    def reduce(self,x):
        require(torch.is_tensor(x) and x.dtype==torch.bfloat16 and x.is_contiguous(),'ROW38_INPUT_LAYOUT_UNREVIEWED')
        require(len(self.runner.input_batch.req_ids)==1,'ROW38_SERIAL_REQUEST_REQUIRED')
        calls=self.forward_calls[-1];name=self.sites[0];ordinal=calls.get(name,0)+1;calls[name]=ordinal
        event=dict(site=name,request_ids=list(self.runner.input_batch.req_ids),forward=len(self.forward_calls),ordinal=ordinal,
                   group=self.group,eligible=True,applied=False,changed=0,changed_elements=0,consumed=False,restored=False,failed=False)
        self.events.append(event)
        if not self.fault:return self.original(x)
        # Both ranks sample the first collective on every real forward. The
        # source-pinned dense TP path has the same collective order on both.
        original_sha=fingerprint(x)
        reference=self.original(x.detach().clone()) if ordinal==1 else None
        operand=x.detach().clone();token=self.region_leases.acquire(operand)
        event['before_sha256']=fingerprint(operand)
        transformed,metrics=quantize_dequantize(operand)
        self.region_leases.write(token,transformed)
        event.update(applied=True,changed=int(metrics['changed_elements']>0),changed_elements=metrics['changed_elements'],quantization=metrics,
                     argument_data_ptr=int(operand.data_ptr()),argument_sha256=fingerprint(operand))
        result=self.original(operand)
        self.region_leases.complete(self.region_leases.stream())
        require(result is operand,'ROW38_BACKEND_INPLACE_CONTRACT_CHANGED')
        # Snapshot the completed, legitimate backend output before restoration.
        # This acknowledgement is restricted to our private, strongly held
        # operand and the source-validated in-place collective return identity.
        output=result.detach().clone();self.region_leases.complete(self.region_leases.stream())
        lease=self.region_leases._get(token)
        require(lease['tensor'] is operand and identity(operand)==lease['identity'] and exact(operand,output),
                'ROW38_BACKEND_OUTPUT_NOT_PROVEN')
        lease.update(expected=output.detach().clone(),version=version(operand))
        self.region_leases.consumed(token)
        event.update(consumed=True,consumer_operator='HcclAllReduce',same_stream_completed=True,
                     output_sha256=fingerprint(output),backend_input_output_alias=True)
        if reference is not None:event['paired_reference']=paired_output_error(reference,output)
        self.region_leases.restore(token)
        event.update(restored=True,restored_sha256=fingerprint(operand),original_argument_unchanged=fingerprint(x)==original_sha,
                     restore_target='PRIVATE_COLLECTIVE_OPERAND_RETURNED_OUTPUT_RETAINED')
        require(event['original_argument_unchanged'] and event['before_sha256']==event['restored_sha256'],'ROW38_INPUT_RESTORE_FAILED')
        return output

    def finish_forward(self):
        require(self.active and not self.pending,'ROW38_FORWARD_OR_RESTORE_INCOMPLETE')
        self.active=False

    def close(self):
        require(not self.pending,'ROW38_LEASES_REMAIN')
        if self.active:self.finish_forward()
        for mod,name in reversed(self.aliases):
            require(getattr(mod,name) is self.wrapper,'ROW38_WRAPPER_OWNER_CHANGED')
            setattr(mod,name,self.original)
        self.aliases.clear()
        for h in self.hooks:h.remove()
        self.hooks.clear()
        directory=os.environ.get('DCAT_ROW38_EVIDENCE')
        if directory and self.fault:
            p=Path(directory)/('row38-rank'+str(torch.distributed.get_rank())+'.jsonl')
            with p.open('a') as f:f.write(json.dumps(dict(pid=os.getpid(),rank=torch.distributed.get_rank(),group=self.group,events=self.events,forward_calls=self.forward_calls,resources_zero=not self.pending and not self.aliases and not self.hooks))+'\n')
