"""V4.1: temporary K rotation rows, SWA publication and the sparse MLA reader.

Keep the actual KV write in the framework, on its own stream. Never modify
a registered rotation table or substitute the reader's cache.
"""
import sys

import torch

from .quant import same
from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v2 import require, _hash
from .service_admission import location_identity
from .service_catalogue import ROTARY
from .service_prepared_text import TextOperand, valid_delta
from .service_qsa_input import observe_modules
from .bindings.interfaces import method as check_method
from .bindings.a5_cache import backend, plane, PackedRead
from .service_swa_map import locations, operands, check_reader
from .service_v41_text import DSA, MODEL, SOURCES, first_decoder, decoder_heads

ROPE='vllm_ascend.ops.rope_dsv4'
DEVICE='vllm_ascend.device.device_op'
DEPS={MODEL:SOURCES[MODEL], DSA:SOURCES[DSA],
      ROPE:'9cbcd2cb2a1123dcbf5afc3999025035d155dfd3b160f186c36aebb5aa7c706b',
      DEVICE:'2a2512595a08b1fd58f69772cf3cc830c0b62f702365f80160c7fa6df3981a5d'}


def table(attn):
    return sys.modules[ROPE].get_full_cos_and_sin_dsa_for_layer(attn.rotary_emb.layername)


def memory(attn):
    # MRv1 stores one plane per virtual engine. MRv2 exposes that plane
    # directly. Indexing the latter would drop its physical block dimension.
    planes = attn.dsa_attn.swa_cache_layer.kv_cache
    if isinstance(planes, (tuple,list)):
        require(len(planes)==1, 'TEXT_SWA_VIRTUAL_ENGINE')
        planes = planes[0]
    require(isinstance(planes,torch.Tensor) and planes.ndim==4, 'TEXT_SWA_PLANE')
    return planes


class SWAReader(TextOperand):
    model='v41'

    def attach(self):
        x=self.live
        x._bind(x.impl,'_prepare_inputs_and_caches',self.scope)
        x._bind(x.impl,'_forward_attention',self.attention)
        x._bind(x.operators,'inplace_partial_rotary_mul',self.rotate)
        if x.packed is not None:
            reader=PackedRead(self)
            x._bind(x.operators,'kv_compress_epilog_v2',reader.publish)
            x._bind(x.packed,'mixed_quant_sparse_flash_mla',reader.consume)
            return
        x._bind(x.dsa,'scatter_cache_sk',self.scatter)
        x._bind(x.operators,'npu_sparse_flash_mla',self.consume)

    def scope(self,base,attn,hidden_states,metadata,metadata_by_prefix):
        if not self.in_step():
            return base(attn,hidden_states,metadata,metadata_by_prefix)
        x=self.live
        try:
            require(x.bound() and attn is x.module and x.pending is None,'TEXT_SWA_REBOUND')
            swa=metadata.swa
            n=swa.num_actual_tokens
            info=self.frame(n)
            cache=x.cache
            proof={}
            coords=locations(swa,info[0],cache,window=attn.window_size,proof=proof)
            pair=metadata.rope(attn.rotary_emb.layername,n)
            positions=swa.positions[:n]
            co,si,donors=operands(x.tables,pair,positions,info[0],x.spec)
            delta=valid_delta(torch.cat(pair,-1),torch.cat((co,si),-1),info[0])
            if not delta['changed'] and info[2] in x.examples:
                info=(*info[:3],False)
            # Record at most three witnesses per sequence. No request history.
            if info[-1]:
                sample=[]
                for part in info[0][:8]:
                    for k in range(max(part.start,part.stop-3),part.stop):
                        sample.append([int(positions[k]),int(donors[k]),*coords[k]])
                delta.update(mapping=sample,geometry=list(cache.shape),reader=x.spec.role.reader('v41'),
                             overlap=x.impl.multistream_dsv4_dsa_overlap,
                             operand=[_hash(co),_hash(si)],reference=[_hash(t) for t in pair])
            x.pending=dict(phase='prepare',info=info,metrics=delta,swa=swa,shape=n,
                           original=pair,pair=(co,si),positions=positions,coords=coords,proof=proof)
        except Exception as exc:
            self.failure(exc)
        output=base(attn,hidden_states,metadata,metadata_by_prefix)
        if x.pending is not None and x.pending['phase']!='scattered':
            self.failure(ValueError('TEXT_SWA_MISSING_PUBLICATION'))
        return output

    def attention(self,base,attn,q,metadata,compressed_indices,*a,**kw):
        state=self.live.pending
        if self.in_step() and state is not None:
            if (attn is self.live.module and state['phase']=='scattered'
                    and state['swa'] is metadata.swa and compressed_indices is None):
                state.update(phase='reading',query=q)
            else:
                self.failure(ValueError('TEXT_SWA_ATTENTION_MISMATCH'))
        result=base(attn,q,metadata,compressed_indices,*a,**kw)
        if self.in_step() and self.live.pending is not None:
            self.failure(ValueError('TEXT_SWA_MISSING_MLA'))
        return result

    def rotate(self,base,value,cos,sin,*a,**kw):
        state=self.live.pending
        if not self.in_step() or state is None or state['phase']!='prepare':
            return base(value,cos,sin,*a,**kw)
        try:
            # The first SWA projection is K; the Q and inverse calls must pass unchanged.
            require(value.shape==(state['shape'],1,1,self.live.module.head_dim) and
                    value.dtype==torch.bfloat16 and not a and not kw.get('negate_sin') and
                    kw.get('rotary_mode')=='interleave' and list(kw.get('partial_slice',()))==[self.live.module.nope_head_dim,self.live.module.head_dim] and
                    same(cos,state['original'][0]) and same(sin,state['original'][1]),
                    'TEXT_SWA_ROTARY_OPERAND')
            co,si=state['pair']
            if state['info'][-1]:
                state['source']=_hash(value)
            state.update(phase='rotating',value=value)
        except Exception as exc:
            self.failure(exc)
            return base(value,cos,sin,*a,**kw)
        # Keep the same in-place destination. No replay after a native failure.
        result=base(value,co,si,*a,**kw)
        state['phase']='rotated'
        return result

    def scatter(self,base,cache,idx,values):
        result=base(cache,idx,values)
        state=self.live.pending
        if not self.in_step() or state is None or state['phase']!='rotated':
            return result
        try:
            require(same(cache,self.live.cache) and same(values,state['value'][:,0,0]) and
                    same(idx,state['swa'].slot_mapping),'TEXT_SWA_SCATTER')
            state['phase']='scattered'
        except Exception as exc:
            self.failure(exc)
        return result

    def checked_read(self,base,state,q,*a,**kw):
        return base(q,*a,**kw)

    def consume(self,base,q,*a,**kw):
        state=self.live.pending
        if not self.in_step() or state is None:
            return base(q,*a,**kw)
        # The framework joins its KV stream before attention. Check the actual
        # cache after that join, at the operator that reads the pages.
        try:
            swa=state['swa']
            cache=kw.get('ori_kv')
            n=state['shape']
            count=swa.num_reqs
            require(state['phase']=='reading' and same(q,state['query']) and q.shape[0]==n and
                    same(cache,self.live.cache) and kw.get('cmp_ratio')==0 and
                    kw.get('layout_kv')=='PA_BBND' and
                    same(kw.get('ori_block_table'),swa.block_table[:count]) and
                    same(kw.get('cu_seqlens_q'),swa.query_start_loc[:count+1]) and
                    same(kw.get('seqused_ori_kv'),swa.seq_lens[:count]),'TEXT_SWA_READER')
            check_reader(swa,self.live.module.window_size,state['proof'],kw)
            idx=swa.slot_mapping[:n]
            require(idx.cpu().tolist()==state['coords'],'TEXT_SWA_SLOT_DRIFT')
            used=cache[idx[:,0].long(),idx[:,1].long(),0]
            require(torch.equal(used,state['value'][:,0,0]),'TEXT_SWA_NOT_PUBLISHED')
            if state['info'][-1]:
                state['metrics']['cache_read']=_hash(used)
        except Exception as exc:
            self.failure(exc)
            return base(q,*a,**kw)
        result=self.checked_read(base,state,q,*a,**kw)
        self.live.pending=None
        if self.live.first_failure:
            return result
        try:
            require(isinstance(result,tuple) and result[0].shape==q.shape,'TEXT_SWA_MLA_OUTPUT')
            proof=state['proof']
            self.finish(state['info'],n,result[0],state['metrics'],state.get('source'))
            self.live.checked_bands+=1
            self.live.expired_aliases+=proof['stale']
            if self.live.expired_sample is None:
                self.live.expired_sample=proof['witness']
        except Exception as exc:
            self.failure(exc)
        return result


class V41Rotary(SqueezeV1):
    def __init__(self,runner,module,ops,spec,*,measure=False):
        self._init_schedule(runner,module,ops,spec,measure)
        self.packed=backend(module)
        self.impl=module.v41_impl
        self.operators=torch.ops._C_ascend
        self.dsa=sys.modules[DSA]
        self.cache=memory(module)
        self.tables=table(module)
        self.checked_bands=0
        self.expired_aliases=0
        self.expired_sample=None
        self.path=SWAReader(self)
        require(self.bound(),'TEXT_SWA_REBOUND')

    @staticmethod
    def operands(module):
        cache=memory(module)
        # KV pages are owned and recycled by the framework. These are only
        # their geometry and the hashes of the actual immutable source tables.
        return dict(geometry=list(cache.shape),dtype=str(cache.dtype),
                    tables=[dict(shape=list(t.shape),dtype=str(t.dtype),sha256=_hash(t))
                            for t in table(module)])

    def bound(self):
        return (self.module.v41_impl is self.impl and backend(self.module) is self.packed
                and same(memory(self.module),self.cache) and
                all(same(x,y) for x,y in zip(table(self.module),self.tables,strict=True)))

    def attach(self):
        require(not self.pins and not self.steps,'D032_ALREADY_ATTACHED')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'_prepare_inputs',self.prepare)
            self.path.attach()
        except Exception:
            self.detach()
            raise

    def execute(self,base,scheduler_output,*args,**kwargs):
        def forward(*a,**kw):
            result=base(*a,**kw)
            if self.pending is not None:
                self.path.failure(ValueError('TEXT_SWA_MISSING_READER:'+self.pending['phase']))
            return result
        return super().execute(forward,scheduler_output,*args,**kwargs)

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader('v41'),
                    swa_band=dict(window=self.module.window_size,checked=self.checked_bands,
                                  expired_aliases=self.expired_aliases,sample=self.expired_sample))


def rotary_candidate(runner,identity):
    path,layer=first_decoder(runner)
    attn=layer.self_attn
    impl=attn.v41_impl
    site=path+'.self_attn'
    evidence=observe_modules(DEPS)
    model,dsa,device=(sys.modules[k] for k in (MODEL,DSA,DEVICE))
    require(type(layer) is model.DeepseekV41DecoderLayer
            and type(attn) is model.DeepseekV41Attention and type(impl) is dsa.AscendDSAV41Impl
            and layer.forward.__func__ is model.DeepseekV41DecoderLayer.forward
            and attn.forward.__func__ is model.DeepseekV41Attention.forward
            and impl.forward.__func__ is dsa.AscendDSAV41Impl.forward
            and impl._prepare_inputs_and_caches.__func__ is dsa.AscendDSAV41Impl._prepare_inputs_and_caches
            and impl._forward_attention.__func__ is dsa.AscendDSAV41Impl._forward_attention
            and dsa.DeviceOperator is device.DeviceOperator, 'TEXT_SWA_BINDING')
    require(runner.model.get_submodule(site) is attn and
            runner.vllm_config.compilation_config.static_forward_context.get(attn.v41_layer_name) is attn
            and [n for n,m in runner.model.named_modules(remove_duplicate=False) if m is attn]==[site],
            'TEXT_SWA_REGISTRATION')
    for obj,name in ((layer,'forward'),(attn,'forward'),(impl,'forward'),
                     (impl,'_prepare_inputs_and_caches'),(impl,'_forward_attention')):
        check_method(obj,name,getattr(type(obj),name))
    cache=memory(attn)
    packed=backend(attn)
    require(impl.role.compress_ratio==0 and not impl.role.has_long_context
            and
            0<=attn.nope_head_dim<attn.head_dim and cache.ndim==4 and
            (plane(cache) is not None if packed is not None else
             tuple(cache.shape[-2:])==(1,attn.head_dim) and cache.dtype==torch.bfloat16),
            'TEXT_SWA_UNPROVEN_LAYOUT')
    ops=torch.ops._C_ascend
    require(callable(ops.inplace_partial_rotary_mul) and (
            callable(ops.kv_compress_epilog_v2) if packed is not None else
            callable(ops.npu_sparse_flash_mla) and callable(dsa.scatter_cache_sk)),'TEXT_SWA_OPS')
    ownership=decoder_heads(runner,layer,identity)
    plan=dict(sources=sorted(DEPS),consumer=ROTARY.reader('v41'),name=attn.v41_layer_name,
              sequence_parallel=layer.use_sequence_parallel,
              overlap=impl.multistream_dsv4_dsa_overlap)
    require(type(plan['overlap']) is bool and type(plan['sequence_parallel']) is bool,
            'TEXT_V41_STREAMS')
    replica=V41Rotary.operands(attn)
    proof=location_identity(identity,site,V41Rotary.__name__,ownership,
                            dict(operands=replica,role=ROTARY.version,dispatch=plan))
    return (dict(site=site,method=V41Rotary.__name__,role=ROTARY.key,dispatch=plan,
                 ownership=ownership,witness=proof,replica=replica,upstream=evidence),attn,V41Rotary)
