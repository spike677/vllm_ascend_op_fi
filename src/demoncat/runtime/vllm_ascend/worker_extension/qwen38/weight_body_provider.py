"""Census/source-bound row2 int8 body, with whole-allocation byte witnesses."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from .weight_scale import WeightScaleProvider
from .physical_storage_witness import PhysicalStorageWitness
from fault_injection.engines.persistent_parameters import transform,BACKUP_LIMIT_BYTES
from fault_injection.engines.region_lease import RegionLeases,identity,exact
from fault_injection.effect_summary import numeric_change
from fault_injection.sites.mla28 import fingerprint
from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_regions import PersistentRegions,PersistentRegion
from demoncat.runtime.vllm_ascend.worker_extension.providers._scope import reject_unknown
from demoncat.runtime.vllm_ascend.worker_extension.serving_context import require
from ..model_failure import provider_action,model_step,after_real_result


class WeightBodyProvider(WeightScaleProvider):
    maximum_backup_bytes=BACKUP_LIMIT_BYTES
    operator='npu::npu_quant_matmul'
    def __init__(self,*args,mechanism,**kwargs):
        super().__init__(*args,mechanism=mechanism,**kwargs)
        require(mechanism in ('external.row2_faulty_requant','external.row2_param_perturb'),'WEIGHT_BODY_VARIANT_UNKNOWN')
        self.variant='weight_faulty_requant' if mechanism.endswith('faulty_requant') else 'weight_param_perturb'
        self.body=self.module.weight;self.label=self.label.removesuffix('weight_scale')+'weight'
        require(self.body.dtype==torch.int8 and self.body.is_contiguous() and self.body.storage_offset()==0,'WEIGHT_BODY_BASE_INT8_REQUIRED')
        census=self.context['census'];readers=census['parameter_readers'].get(self.label,{})
        require(readers.get('operator')=='npu::npu_quant_matmul' and readers.get('argument')=='x2'
            and readers.get('readers')==[dict(operator='npu::npu_quant_matmul',argument='x2')], 'WEIGHT_BODY_ACTUAL_READER_REQUIRED')
        # The pinned unchunked W8A8 source replaces weight.data with NZ and has
        # no retained ND/prepack body. Reject unexpected tensor attributes.
        tensors=dict(self.module.named_parameters(recurse=False));tensors.update(self.module.named_buffers(recurse=False))
        tensors.update({k:v for k,v in vars(self.module).items() if isinstance(v,torch.Tensor)})
        require(set(tensors)<= {'weight','weight_scale','weight_offset','weight_scale_fp32','bias','quant_bias'},'WEIGHT_BODY_UNKNOWN_DERIVED_COPY')
        self.objects={'weight':self.body,**{k:v for k,v in tensors.items() if k!='weight'}}
        prefix=self.label.removesuffix('weight');desc={d['name']:d for d in census['parameters']}
        self.reserved=0
        for name,tensor in self.objects.items():
            row=desc.get(prefix+name,{})
            require(type(row.get('physical_storage_bytes')) is int and row['physical_storage_bytes']>0,'WEIGHT_PHYSICAL_SIZE_UNPROVEN')
            self.reserved+=4*row['physical_storage_bytes']
        require(self.reserved<=BACKUP_LIMIT_BYTES,'WEIGHT_BODY_BACKUP_EXCEEDS_256_MIB')
        self.witnesses={};self.byte_proofs={};self.body_identity=identity(self.body)

    def install(self):
        require('execute_model' not in vars(self.runner),'V2_RUNNER_ALREADY_OWNED')
        original=self.runner.execute_model;provider=self
        class Reader(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                kwargs=kwargs or {};values={k.name:v for k,v in zip(func._schema.arguments,args)};values.update(kwargs)
                match=func._schema.name==provider.operator and values.get('x2') is provider.body
                if match:
                    lease=provider.regions.leases._get(provider.regions.entries['weight']['token'])
                    require(exact(provider.body,lease['expected']),'WEIGHT_BODY_UNEXPECTED_MUTATION')
                    require(values.get('scale') is provider.scale,'WEIGHT_BODY_SCALE_READER_CHANGED')
                    control_args=dict(values);control_args['x2']=lease['backup'];control=func(**control_args)
                result=func(*args,**kwargs)
                with after_real_result():
                    if match:
                        provider.regions.consumed('weight',provider.operator+':x2',request_generation=provider.current_request)
                        provider.requests.append(dict(request_id=provider.current_request,consumer='npu::npu_quant_matmul',
                            consumed_changed_body=True,scale_reader_proven=True,device_read_complete=True,
                            input_before_sha256=fingerprint(lease['backup']),input_after_sha256=fingerprint(provider.body),
                            paired_output=numeric_change(control.cpu(),result.cpu())))
                return result
        def execute(scheduler,*args,**kwargs):
            ids=list(scheduler.num_scheduled_tokens);require(len(ids)<=1,'WEIGHT_BODY_SERIAL_REQUESTS_ONLY')
            if not ids:return original(scheduler,*args,**kwargs)
            provider.current_request=ids[0];provider.inside+=1
            try:
                with model_step(provider),Reader():return original(scheduler,*args,**kwargs)
            except BaseException as e:provider.failure=str(e);raise
            finally:provider.inside-=1
        self.runner.execute_model=execute;self.hook=execute

    def close(self):
        self.boundary()
        # Shared restore refuses intervening logical updates before any copy.
        super().close()
        try:
            self.byte_proofs={name:w.restored() for name,w in self.witnesses.items()}
        except BaseException as e:
            self.failure=str(e);raise

    @provider_action
    def dispatch(self,action,settings,*,owner,generation):
        if action=='prepare':self.bind(owner,generation)
        self.verify(owner,generation);reject_unknown(settings)
        if action=='prepare':self.boundary()
        elif action=='register':
            self.witnesses={name:PhysicalStorageWitness(t,maximum_bytes=BACKUP_LIMIT_BYTES) for name,t in self.objects.items()}
            leases=RegionLeases(owner,generation,stream=torch.npu.current_stream,complete=lambda s:s.synchronize())
            self.regions=PersistentRegions(leases,boundary=self.boundary,maximum_bytes=self.maximum_backup_bytes)
            descriptors=[PersistentRegion(name,t,'persistent_weight',identity(t),lambda t=t:identity(t),
                (self.operator+':x2',) if name=='weight' else ('SOURCE_AUDITED_UNCHANGED_AUXILIARY',),()) for name,t in self.objects.items()]
            self.regions.prepare(descriptors);self._registered=True
        elif action=='check':self.boundary();require(self._registered,'WEIGHT_BODY_REGISTER_REQUIRED')
        elif action=='enable':
            self.boundary();self.install();self.regions.write('weight',transform(self.body,self.variant));self.enabled=True
        elif action in ('disable','unregister','clean','abort','recover'):
            self.close()
            if action in ('unregister','clean'):self._registered=False
        else:raise ValueError('WEIGHT_BODY_ACTION_UNKNOWN')
        return self.query(owner=owner,generation=generation)

    def query(self,**kwargs):
        result=super().query(**kwargs)
        result.update(named_variant=self.variant,reserved_backup_bytes=self.reserved,physical_byte_proofs=self.byte_proofs,
            derived_copy='SOURCE_AUDITED_SINGLE_NZ_BODY_AUXILIARIES_UNCHANGED',reader_count_basis='actual_qmm_calls',
            write_count_basis='persistent_region_writes')
        if self.failure:result['recovery']=dict(bytes_restored=False,resources_zero=False)
        return result
