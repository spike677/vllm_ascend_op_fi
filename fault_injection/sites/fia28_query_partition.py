"""Named effect proxy: legal native FIA query32 grouping and rounding changes.

Does not reproduce native B8 internal tiling or identify the historical root.
This module alone grants no deployment registration.
"""
import hashlib,inspect,json,os
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from .gqa28 import SOURCE_SHA
from .mla28 import require,fingerprint

MECHANISM = '28.fia.query_partition_proxy'
EXTERNAL_MECHANISM = 'external.row28_legal_query32_proxy'


def query_partitions(length,tile):
    require(type(length) is int and length>1,'ROW28_FRESH_PREFILL_REQUIRED')
    require(type(tile) is int and tile in (32,64,128,256),'ROW28_QUERY_TILE_UNREVIEWED')
    return [(start,min(length,start+tile)) for start in range(0,length,tile)]


class FIA28QueryPartitionSite:
    def __init__(self,model,runner,*,fault,region_leases,query_tile=32):
        query_partitions(2,query_tile)
        self.model=model;self.runner=runner;self.fault=fault;self.region_leases=region_leases;self.query_tile=query_tile
        self.events=[];self.sites=[];self.forward_calls=[];self.uncovered=[]
        self.hooks=[];self.methods=[];self.pending={};self.gates={}

    def enter(self,*unused):
        require(not self.pending,'ROW28_PREVIOUS_CONSUMER_INCOMPLETE')
        self.forward_calls.append({})

    def install(self):
        self.hooks.append(self.model.register_forward_pre_hook(self.enter))
        for name,module in self.model.named_modules():
            impl=getattr(module,'impl',None)
            if type(impl).__name__!='AscendAttentionBackendImpl':continue
            require(hashlib.sha256(Path(inspect.getsourcefile(type(impl))).read_bytes()).hexdigest()==SOURCE_SHA,'ROW28_FIA_SOURCE_UNREVIEWED')
            require(impl.sliding_window is None and impl.sinks is None,'ROW28_FULL_CAUSAL_ONLY')
            require('forward_impl' not in vars(impl),'ROW28_FOREIGN_WRAPPER')
            parent=self.model.get_submodule(name.rsplit('.',1)[0]);self.sites.append(name)
            def projected(mod,args,out,_name=name,_parent=parent):
                x=out[0]
                self.gates[_name]=(x[...,:_parent.q_size*2].view(x.shape[0],_parent.num_heads,-1).chunk(2,-1)[1].reshape(x.shape[0],-1)
                                   if _parent.attn_output_gate else None)
            self.hooks.append(parent.qkv_proj.register_forward_hook(projected))
            original=impl.forward_impl
            def wrapped(*args,_name=name,_original=original,**kwargs):
                return self.call(_name,_original,args,kwargs)
            impl.forward_impl=wrapped;self.methods.append((impl,'forward_impl',wrapped))
            def pre(mod,args,_name=name):
                lease=self.pending.get(_name)
                if lease is None:return
                expected=lease['replacement'].reshape(args[0].shape)
                gate=self.gates[_name]
                if gate is not None:expected=expected*torch.sigmoid(gate)
                require(torch.equal(args[0],expected),'ROW28_REAL_OPROJ_VALUE_MISMATCH')
                require(torch.npu.current_stream()==lease['stream'],'ROW28_CONSUMER_STREAM_CHANGED')
                actual=lease['actual']
                require(torch.equal(actual,lease['backup']) or torch.equal(actual,lease['replacement']),'ROW28_UNEXPECTED_OUTPUT_MUTATION')
                self.region_leases.observe_output_copy(lease['actual_token'],actual.detach().clone())
                lease['event'].update(consumed=True,consumer_module=_name.rsplit('.',1)[0]+'.o_proj',
                    consumer_kind='ACTUAL_GATED_INPUT_FULL_TENSOR_EXACT',consumer_operator=type(mod).__module__+'.'+type(mod).__qualname__+'.forward')
            def post(mod,args,out,_name=name):
                lease=self.pending.get(_name);self.gates.pop(_name,None)
                if lease is None:return
                require(lease['event']['consumed'],'ROW28_CONSUMER_NOT_OBSERVED')
                self.region_leases.complete(lease['stream'])
                for token in (lease['replacement_token'],lease['actual_token']):
                    self.region_leases.consumed(token);self.region_leases.restore(token)
                require(fingerprint(lease['replacement'])==fingerprint(lease['actual'])==lease['event']['before_sha256'],'ROW28_BYTES_NOT_RESTORED')
                lease['event'].update(restored=True,restored_sha256=fingerprint(lease['actual']))
                del self.pending[_name]
            self.hooks.extend([parent.o_proj.register_forward_pre_hook(pre),parent.o_proj.register_forward_hook(post)])
        require(len(self.sites)==16,'ROW28_REAL_FULL_ATTENTION_COUNT_CHANGED')
        return self.sites

    def call(self,name,original,args,kwargs):
        require(name not in self.pending,'ROW28_REGION_OVERLAP')
        ids=list(self.runner.input_batch.req_ids);require(len(ids)==1,'ROW28_SINGLE_REQUEST_REQUIRED')
        calls=self.forward_calls[-1];calls[name]=calls.get(name,0)+1
        event=dict(site=name,request_id=ids[0],request_ids=ids,forward=len(self.forward_calls),ordinal=calls[name],observed=True,
                   eligible=False,applied=False,changed=0,changed_elements=0,consumed=False,restored=False,failed=False)
        self.events.append(event);candidate={};outer=self
        class Control(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                kwargs=kwargs or {}
                if 'npu_fused_infer_attention_score' not in func._schema.name:return func(*args,**kwargs)
                a={s.name:v for s,v in zip(func._schema.arguments,args)};a.update(kwargs)
                q,k,v=[a[n] for n in ('query','key','value')]
                fresh=a.get('input_layout')=='TND' and a.get('block_table') is None and q.shape[0]>1
                event['eligible']=bool(fresh)
                if not fresh:event['reason']='DECODE_OR_CACHED_PREFIX_OUTSIDE_PREFILL_VARIANT'
                normal=func(*args,**kwargs)
                if not fresh or not outer.fault:return normal
                require(q.dtype==k.dtype==v.dtype==torch.bfloat16 and q.shape[-1]==256,'ROW28_REAL_DTYPE_OR_HEAD_UNREVIEWED')
                require(a.get('sparse_mode')==3 and a.get('actual_seq_lengths')==a.get('actual_seq_lengths_kv')==[q.shape[0]] and k.shape[0]==q.shape[0],'ROW28_CAUSAL_BOUNDARIES_UNPROVEN')
                require(not candidate,'ROW28_MULTIPLE_FIA_CALLS_UNREVIEWED')
                parts=[];segments=query_partitions(q.shape[0],outer.query_tile)
                for start,end in segments:
                    b=dict(a,query=q[start:end],key=k[:end],value=v[:end],actual_seq_lengths=[end-start],actual_seq_lengths_kv=[end])
                    parts.append(func(**b)[0])
                value=torch.cat(parts,dim=0)
                require(torch.isfinite(value).all().item(),'ROW28_NONFINITE_CONTROL')
                candidate['value']=value
                diff=(value.float()-normal[0].float()).abs()
                event.update(query_segments=segments,key_set='EACH_GLOBAL_QUERY_I_USES_KEYS_0_THROUGH_I_ONCE',
                    query_tile=outer.query_tile,operator_changed_elements=int((value!=normal[0]).sum()),
                    operator_max_abs=float(diff.max()),dtype=str(q.dtype),sparse_mode=3,
                    route='NATIVE_LEGAL_QUERY_GROUPING',b8_internal_tiling_correspondence_proven=False)
                return normal
        with Control():result=original(*args,**kwargs)
        if not candidate:return result
        value=candidate['value'].reshape_as(result);replacement=result.clone();backup=result.clone()
        tokens=dict(replacement_token=self.region_leases.acquire(replacement),actual_token=self.region_leases.acquire(result))
        self.region_leases.write(tokens['replacement_token'],value)
        changed=int((replacement!=backup).sum())
        event.update(applied=True,changed=int(changed>0),changed_elements=changed,before_sha256=fingerprint(backup),after_sha256=fingerprint(replacement))
        self.pending[name]=dict(replacement=replacement,actual=result,backup=backup,event=event,stream=torch.npu.current_stream(),**tokens)
        return replacement

    def finish_forward(self):
        require(not self.pending and not self.region_leases.count(),'ROW28_FORWARD_RECOVERY_INCOMPLETE')

    def close(self):
        self.finish_forward()
        for obj,name,wrapper in reversed(self.methods):
            require(vars(obj).get(name) is wrapper,'ROW28_WRAPPER_OWNER_CHANGED');delattr(obj,name)
        self.methods.clear()
        for h in self.hooks:h.remove()
        self.hooks.clear();self.gates.clear()
        directory=os.environ.get('BLUE_ROW28_EVIDENCE')
        if directory and self.fault:
            with (Path(directory)/f'row28-rank{torch.distributed.get_rank()}.jsonl').open('a') as f:
                f.write(json.dumps(dict(events=self.events,forward_calls=self.forward_calls,resources_zero=True))+'\n')
