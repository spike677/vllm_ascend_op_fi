"""Read-only actual-model census. Never grants persistent provider qualification."""
import hashlib,inspect,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from demoncat.runtime.vllm_ascend.controller import DemoncatWorkerExtension


def tensor_format(tensor, get_npu_format, get_storage_size=None):
    # CPU-resident auxiliary scales have no Ascend storage descriptor.
    # Never call a device-specific operator on them or invent ND format=2.
    if tensor.device.type not in ('npu', 'privateuseone'):
        return dict(format=None, format_reason='NON_NPU_STORAGE', device=str(tensor.device),physical_storage_bytes=tensor.untyped_storage().nbytes())
    return dict(format=int(get_npu_format(tensor)), format_reason=None, device=str(tensor.device),
        physical_storage_bytes=None if get_storage_size is None else int(get_storage_size(tensor))*tensor.element_size())


class CensusExtension(DemoncatWorkerExtension):
    def demoncat_persistent_census(self,action):
        import torch
        import torch_npu
        from torch.utils._python_dispatch import TorchDispatchMode
        from fault_injection.engines.region_lease import identity
        if action=='start':
            runner=self.model_runner;model=runner.model
            if 'execute_model' in vars(runner):raise RuntimeError('CENSUS_RUNNER_ALREADY_WRAPPED')
            refs={};descriptors=[];parameters=[];implementations={};full=[];module_types={}
            def tensor_key(t):
                if not isinstance(t,torch.Tensor):return None
                return (str(t.device),t.untyped_storage()._cdata,t.storage_offset(),tuple(t.shape),str(t.dtype))
            for name,module in model.named_modules():
                cls=type(module)
                if any(word in name.lower() for word in ('lm_head','embed_tokens','mlp','act_fn')):
                    module_types[name]=dict(class_name=cls.__module__+'.'+cls.__qualname__)
                    for field in ('org_vocab_start_index','org_vocab_end_index','num_org_elements','num_embeddings_per_partition','org_vocab_size','vocab_start_index','vocab_end_index'):
                        value=getattr(module,field,None)
                        if type(value) in (int,str,bool):module_types[name][field]=value
                    shard=getattr(module,'shard_indices',None)
                    if shard is not None:
                        module_types[name]['shard_indices']={k:getattr(shard,k) for k in ('org_vocab_start_index','org_vocab_end_index','num_org_elements','added_vocab_start_index','added_vocab_end_index') if type(getattr(shard,k,None)) is int}
                impl=getattr(module,'impl',None)
                if impl is not None and type(impl).__name__=='AscendAttentionBackendImpl':full.append(name)
                quant=getattr(module,'quant_method',None)
                for obj in (module,quant,impl):
                    if obj is not None:
                        cls=type(obj);file=inspect.getsourcefile(cls)
                        if file and Path(file).is_file():
                            implementations[cls.__module__+'.'+cls.__name__]=dict(file=file,sha256=hashlib.sha256(Path(file).read_bytes()).hexdigest())
                tensors=dict(module.named_parameters(recurse=False));tensors.update(module.named_buffers(recurse=False))
                tensors.update({k:v for k,v in vars(module).items() if isinstance(v,torch.Tensor)})
                for attr,tensor in tensors.items():
                    if not any(word in attr for word in ('scale','weight','packed','nz')):continue
                    label=name+'.'+attr;key=tensor_key(tensor)
                    refs.setdefault(key,[]).append(label)
                    descriptor=dict(name=label,shape=list(tensor.shape),stride=list(tensor.stride()),dtype=str(tensor.dtype),
                        contiguous=tensor.is_contiguous(),numel=tensor.numel(),bytes=tensor.numel()*tensor.element_size(),
                        storage_id=str(tensor.untyped_storage()._cdata),storage_offset=tensor.storage_offset(),
                        storage_bytes=tensor.untyped_storage().nbytes(),
                        **tensor_format(tensor,torch_npu.get_npu_format,torch_npu.get_storage_size))
                    parameters.append(descriptor)
                    if 'scale' in attr:descriptors.append(descriptor)
            data=dict(rank=self.rank,full_attention_modules=full,scales=descriptors,implementations=implementations,
                      parameters=parameters,module_types=module_types,parameter_readers={},
                      derived_copy_completeness='UNPROVEN_REQUIRES_SOURCE_AND_READER_AUDIT',
                      requests=[],operators={},scale_readers={},cache_writes=0,cache_read_matches=0,
                      status='READ_ONLY_CENSUS',qualification_granted=False)
            caches=set();current={'ids':[]};methods=[]
            def tensors(x):
                if isinstance(x,torch.Tensor):yield x
                elif isinstance(x,(tuple,list)):
                    for v in x:yield from tensors(v)
            class Observe(TorchDispatchMode):
                def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                    kwargs=kwargs or {};n=func._schema.name
                    if n in ('aten::mm','aten::addmm','aten::linear','aten::matmul') or any(x in n for x in ('quant_matmul','scatter_pa_kv','fused_infer_attention','paged_attention')):
                        a={k.name:v for k,v in zip(func._schema.arguments,args)};a.update(kwargs)
                        data['operators'][n]=data['operators'].get(n,0)+1
                        for arg,value in a.items():
                            for t in tensors(value):
                                key=tensor_key(t)
                                if key in refs:
                                    for label in refs[key]:
                                        tables=[data['parameter_readers']]
                                        if 'scale' in label.rsplit('.',1)[-1]:tables.append(data['scale_readers'])
                                        for table in tables:
                                            # Multiple observed operators are retained separately; a new
                                            # consumer cannot be hidden behind the first reader's name.
                                            records=table.setdefault(label,dict(operator=n,argument=arg,calls=0,requests=[],readers=[]))
                                            records['calls']+=1
                                            reader=dict(operator=n,argument=arg)
                                            if reader not in records['readers']:records['readers'].append(reader)
                                            for rid in current['ids']:
                                                if rid not in records['requests']:records['requests'].append(rid)
                                if 'scatter_pa_kv' in n and 'cache' in arg:
                                    caches.add((str(t.device),t.untyped_storage()._cdata));data['cache_writes']+=1
                                if ('fused_infer_attention' in n or 'paged_attention' in n) and (str(t.device),t.untyped_storage()._cdata) in caches:
                                    data['cache_read_matches']+=1
                    return func(*args,**kwargs)
            # Attention custom-op boundaries suspend an outer TorchDispatchMode.
            # Re-enter inside actual impl methods; do not infer no KV calls from
            # the outer census being blind to these nested calls.
            for name,module in model.named_modules():
                impl=getattr(module,'impl',None)
                if impl is None or type(impl).__name__!='AscendAttentionBackendImpl':continue
                for method in ('reshape_and_cache','do_kv_cache_update','forward_impl'):
                    if method in vars(impl):raise RuntimeError('CENSUS_IMPL_ALREADY_WRAPPED')
                    original_method=getattr(impl,method)
                    def inner(*args,_original=original_method,**kwargs):
                        with Observe():return _original(*args,**kwargs)
                    setattr(impl,method,inner);methods.append((impl,method,inner))
            original=runner.execute_model
            def execute(scheduler,*args,**kwargs):
                current['ids']=list(scheduler.num_scheduled_tokens)
                data['requests'].append(dict(ids=current['ids'],tokens=dict(scheduler.num_scheduled_tokens),
                    finished=list(scheduler.finished_req_ids)))
                with Observe():return original(scheduler,*args,**kwargs)
            runner.execute_model=execute;self._persistent_census=(execute,data,methods)
            return dict(status='CENSUS_ARMED',rank=self.rank,full_attention_count=len(full),scale_count=len(descriptors))
        if action=='stop':
            wrapper,data,methods=self._persistent_census
            if self.model_runner.execute_model is not wrapper:raise RuntimeError('CENSUS_OWNERSHIP_CHANGED')
            for obj,name,wrapper in reversed(methods):
                if vars(obj).get(name) is not wrapper:raise RuntimeError('CENSUS_IMPL_OWNERSHIP_CHANGED')
                delattr(obj,name)
            del self.model_runner.execute_model;del self._persistent_census
            return data
        raise ValueError('CENSUS_ACTION_UNKNOWN')


