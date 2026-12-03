"""Row12 source-pinned persistent LM-head rows; reuses v2 lifecycle/leases.

Only the vocabulary owner mutates rows. Other ranks observe their real head
and sampler as guards. No whole-weight replacement or tied-embedding fallback.
"""
import hashlib,inspect
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from .weight_scale import WeightScaleProvider
from fault_injection.engines.persistent_parameters import lm_head_rows,BACKUP_LIMIT_BYTES
from fault_injection.engines.region_lease import RegionLeases,identity,exact
from fault_injection.sites.mla28 import fingerprint
from fault_injection.effect_summary import numeric_change
from .lm_head_sampler import LMHeadSamplerMode
from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_regions import PersistentRegions,PersistentRegion
from demoncat.runtime.vllm_ascend.worker_extension.providers._scope import Scope,reject_unknown
from demoncat.runtime.vllm_ascend.worker_extension.serving_context import require


def audit_sources():
    from vllm.model_executor.layers import vocab_parallel_embedding,utils
    from vllm_ascend.ops import vocab_parallel_embedding as ascend
    pairs=((vocab_parallel_embedding,'60b116e260d5438513c9bb60370306eed5e9b0ce612bfbe0a3885e64fdf0587b'),
        (ascend,'a4a8517abc3a4f8494f27cc4cc3a876264ef8fea8cfc6de9abdbaf75d42c3b24'),
        (utils,'8d732d33cbc9ebcf18eba9ec3ef3ecedd46d0fc1405beff97d2854fadb7532fd'))
    for obj,sha in pairs:
        require(hashlib.sha256(Path(inspect.getsourcefile(obj)).read_bytes()).hexdigest()==sha,'LM_HEAD_SOURCE_CHANGED')


class LMHeadProvider(WeightScaleProvider):
    maximum_backup_bytes=BACKUP_LIMIT_BYTES
    operator='aten::linear'

    def __init__(self,worker,model,worker_identity,*,mechanism,region_kind):
        Scope.__init__(self,worker,model,worker_identity)
        require(region_kind=='persistent_weight','LM_HEAD_PERSISTENT_WEIGHT_REQUIRED')
        audit_sources()
        self.region_kind=region_kind;self.context=worker._v2_weight_example_context
        self.runner=worker.model_runner;self.enabled=False;self.hook=None;self.sample_hook=None;self.regions=None
        self.failure=None;self.invalidated=False;self.requests=[];self.inside=0;self.parents=[]
        modules=dict(model.named_modules());census=self.context['census']
        choices=[(name,modules[name.removesuffix('.weight')]) for name,row in census['parameter_readers'].items()
            if name.endswith('lm_head.weight') and row['operator']==self.operator and row['argument']=='weight']
        require(len(choices)==1,'LM_HEAD_ACTUAL_UNIQUE_READER_REQUIRED')
        self.label,self.module=choices[0];self.weight=self.module.weight
        require(type(self.module.quant_method).__name__=='UnquantizedEmbeddingMethod','LM_HEAD_UNQUANTIZED_SOURCE_REQUIRED')
        params=dict(self.module.named_parameters(recurse=False));buffers=dict(self.module.named_buffers(recurse=False))
        attrs={k:v for k,v in vars(self.module).items() if isinstance(v,torch.Tensor)}
        require(set(params)<= {'weight','bias'} and not buffers and not attrs,'LM_HEAD_UNKNOWN_DERIVED_COPY')
        desc=next(d for d in census['parameters'] if d['name']==self.label)
        require(desc['format']==2 and desc['contiguous'] is True and str(self.weight.untyped_storage()._cdata)==desc['storage_id'],
            'LM_HEAD_ACTUAL_ND_STORAGE_REQUIRED')
        shard=self.module.shard_indices
        tied=any(p is self.weight or p.untyped_storage()._cdata==self.weight.untyped_storage()._cdata
            for name,m in modules.items() if 'embed_tokens' in name for p in m.parameters(recurse=False))
        self.local_rows=lm_head_rows(self.weight,vocab_start=shard.org_vocab_start_index,vocab_end=shard.org_vocab_end_index,tied=tied)
        self.region=self.weight[self.local_rows[0]:self.local_rows[-1]+1] if self.local_rows else None
        # Only these dense ND rows are copied; a strong ref holds the whole
        # live parent allocation. Private layouts never use this accounting.
        self.reserved=0 if self.region is None else 3*self.region.numel()*self.region.element_size()
        require(self.reserved<=BACKUP_LIMIT_BYTES,'LM_HEAD_BACKUP_EXCEEDS_256_MIB')
        self.original_sha=None;self.sampler_records=[]

    def install(self):
        require(all(k not in vars(self.runner) for k in ('execute_model','sample_tokens')),'LM_HEAD_RUNNER_ALREADY_OWNED')
        original=self.runner.execute_model;sample_original=self.runner.sample_tokens;provider=self
        class Reader(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                kwargs=kwargs or {};values={a.name:v for a,v in zip(func._schema.arguments,args)};values.update(kwargs)
                match=func._schema.name==provider.operator and values.get('weight') is provider.weight
                control=None
                if match and provider.region is not None:
                    saved=provider.regions.leases._get(provider.regions.entries['weight_rows']['token'])['backup']
                    bias=values.get('bias');bias=None if bias is None else bias[provider.local_rows[0]:provider.local_rows[-1]+1]
                    control=func(values['input'],saved,bias)
                result=func(*args,**kwargs)
                if match:
                    event=dict(request_id=provider.current_request,consumer=func._schema.name,guard=provider.region is None,
                        attribution_warning=getattr(provider,'attribution_warning',None))
                    if provider.region is not None:
                        require(exact(provider.region,provider.regions.leases._get(provider.regions.entries['weight_rows']['token'])['expected']),'LM_HEAD_REGION_CHANGED')
                        provider.regions.consumed('weight_rows',provider.operator+':weight',request_generation=provider.current_request)
                        value=result[:,provider.local_rows[0]:provider.local_rows[-1]+1]
                        event.update(paired_output=numeric_change(control.cpu(),value.cpu()),consumed=True,
                            target_token_ids=[10,11,12],weight_sha256=fingerprint(provider.region))
                    provider.requests.append(event)
                return result
        def execute(scheduler,*args,**kwargs):
            ids=list(scheduler.num_scheduled_tokens)
            from ..formal_registration import state as formal_state
            provider.attribution_warning=None
            if len(ids)>1 and formal_state(provider.worker) is not None:
                # Weight lease spans all readers. Do not claim attribution to ids[0].
                provider.attribution_warning='并发时命中归属未知'
            else:require(len(ids)<=1,'LM_HEAD_SERIAL_REQUEST_REQUIRED')
            if not ids:return original(scheduler,*args,**kwargs)
            provider.current_request=ids[0] if len(ids)==1 else 'unattributed-forward-'+str(len(provider.requests))
            provider.inside+=1
            try:
                with Reader():return original(scheduler,*args,**kwargs)
            except BaseException as e:provider.failure=str(e);raise
            finally:provider.inside-=1
        def sample(*args,**kwargs):
            state=provider.runner.execute_model_state
            require(state is not None and isinstance(state.logits,torch.Tensor),'LM_HEAD_REAL_SAMPLER_LOGITS_REQUIRED')
            event=dict(request_id=provider.current_request,eligible=True,applied=False,changed=0,consumed=False,restored=False,failed=False)
            mode=LMHeadSamplerMode(provider)
            mode.watch(state.logits,event,inject=False)
            with mode:result=sample_original(*args,**kwargs)
            require(not mode.pending and event['consumed'],'LM_HEAD_SAMPLER_VALUE_READER_UNPROVEN')
            provider.sampler_records.append(event)
            return result
        self.runner.execute_model=execute;self.hook=execute
        self.runner.sample_tokens=sample;self.sample_hook=sample

    def close(self):
        self.boundary()
        if self.sample_hook is not None:
            require(vars(self.runner).get('sample_tokens') is self.sample_hook,'LM_HEAD_SAMPLE_OWNER_CHANGED')
            del self.runner.sample_tokens;self.sample_hook=None
        super().close()
        if self.original_sha is not None:
            require(fingerprint(self.weight)==self.original_sha,'LM_HEAD_WHOLE_WEIGHT_NOT_RESTORED')

    def dispatch(self,action,settings,*,owner,generation):
        if action=='prepare':self.bind(owner,generation)
        self.verify(owner,generation);reject_unknown(settings)
        if action=='prepare':self.boundary()
        elif action=='register':
            self.original_sha=fingerprint(self.weight)
            self.region_leases=RegionLeases(owner,generation,stream=torch.npu.current_stream,complete=lambda s:s.synchronize())
            self.regions=PersistentRegions(self.region_leases,boundary=self.boundary,maximum_bytes=self.maximum_backup_bytes)
            if self.region is not None:
                allocation=identity(self.region)
                self.regions.prepare([PersistentRegion('weight_rows',self.region,'persistent_weight',allocation,
                    lambda:identity(self.weight[self.local_rows[0]:self.local_rows[-1]+1]),(self.operator+':weight',),())])
            self._registered=True
        elif action=='check':
            self.boundary();require(self._registered,'LM_HEAD_REGISTER_REQUIRED')
        elif action=='enable':
            self.boundary();self.install()
            if self.region is not None:self.regions.write('weight_rows',self.region*.5)
            self.enabled=True
        elif action in ('disable','unregister','clean','abort','recover'):
            self.close()
            if action in ('unregister','clean'):self._registered=False
        else:raise ValueError('LM_HEAD_ACTION_UNKNOWN')
        return self.query(owner=owner,generation=generation)

    def query(self,**kwargs):
        result=super().query(**kwargs)
        result.update(named_variant='token_rows_10_11_12_half',target_token_ids=[10,11,12],local_rows=list(self.local_rows),
            guard_reason=None if self.local_rows else 'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK',
            derived_copy='SOURCE_AUDITED_NO_DERIVED_COPIES',reserved_backup_bytes=self.reserved,
            reader_count_basis='actual_lm_head_weight_calls',write_count_basis='persistent_region_writes',sampler_readers=list(self.sampler_records))
        return result
