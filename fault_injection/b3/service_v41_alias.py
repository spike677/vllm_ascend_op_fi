"""V4.1 alias loss at the registered SWA K/V partial-rotation writer."""
import torch

from .quant import same
from .quant_squeeze_v2 import _hash, require
from .service_admission import location_identity
from .service_alias import equal_bits
from .service_catalogue import ALIAS
from .service_prepared_text import valid_delta
from .service_swa_map import locations
from .service_v41_rotary import V41Rotary, SWAReader, rotary_candidate


class AliasReader(SWAReader):
    def attach(self):
        super().attach()
        x=self.live
        x._bind(x.module.kv_norm, 'forward', self.producer)
        if x.packed is None:
            x._bind(x.operators, 'npu_scatter_nd_update_sk', self.publish)

    def scope(self, base, attn, hidden_states, metadata, metadata_by_prefix):
        if not self.in_step() or self.live.first_failure:
            return base(attn,hidden_states,metadata,metadata_by_prefix)
        x=self.live
        try:
            require(x.bound() and attn is x.module and x.pending is None,'TEXT_ALIAS_OWNER')
            swa=metadata.swa
            n=swa.num_actual_tokens
            info=self.frame(n)
            proof={}
            coords=locations(swa,info[0],x.cache,window=attn.window_size,proof=proof)
            pair=metadata.rope(attn.rotary_emb.layername,n)
            x.pending=dict(phase='prepare',info=info,swa=swa,shape=n,original=pair,coords=coords,
                           metrics={},proof=proof,rotary_start=attn.nope_head_dim)
        except Exception as exc:
            self.failure(exc)
        result=base(attn,hidden_states,metadata,metadata_by_prefix)
        if x.pending is not None and x.pending['phase']!='scattered':
            self.failure(ValueError('TEXT_ALIAS_UNPUBLISHED'))
        return result

    def producer(self,base,*a,**kw):
        value=base(*a,**kw)
        state=self.live.pending
        if self.in_step() and state is not None:
            try:
                require(state['phase']=='prepare' and isinstance(value,torch.Tensor) and
                        value.shape[0]==state['shape'] and value.numel()==state['shape']*self.live.module.head_dim
                        and value.is_contiguous() and value.dtype==torch.bfloat16,
                        'TEXT_ALIAS_PRODUCER')
                state.update(phase='ready',producer=value.view(-1,1,1,self.live.module.head_dim))
            except Exception as exc:
                self.failure(exc)
        return value

    def rotate(self,base,value,cos,sin,*a,**kw):
        state=self.live.pending
        if not self.in_step() or state is None or state['phase']!='ready':
            return base(value,cos,sin,*a,**kw)
        try:
            require(same(value,state['producer']) and not a and not kw.get('negate_sin')
                    and kw.get('rotary_mode')=='interleave'
                    and list(kw.get('partial_slice',()))==[state['rotary_start'],value.size(-1)]
                    and same(cos,state['original'][0]) and same(sin,state['original'][1]),
                    'TEXT_ALIAS_VIEW')
            first=state['rotary_start']
            before=value.clone()
            private=value.clone()
            require(private.untyped_storage().data_ptr()!=value.untyped_storage().data_ptr()
                    and equal_bits(private,before),'TEXT_ALIAS_COPY')
        except Exception as exc:
            self.failure(exc)
            return base(value,cos,sin,*a,**kw)
        # The installed device wrapper returns the original view to the publisher.
        # Keep the native operator result and never replay it, even on a bad witness.
        result=base(private,cos,sin,*a,**kw)
        try:
            require(equal_bits(before,value) and equal_bits(before[...,:first],private[...,:first]),
                    'TEXT_ALIAS_UNEXPECTED_WRITE')
            metrics=valid_delta(before[...,first:],private[...,first:],state['info'][0])
            if state['info'][-1]:
                metrics.update(writer=_hash(private),original=_hash(before),
                               mapping=state['coords'][:8],changed_only_tail=True)
                state['source']=metrics['original']
            state.update(phase='rotated',value=value,before=before,metrics=metrics)
        except Exception as exc:
            self.failure(exc)
        return result

    def scatter(self,base,cache,idx,values):
        state=self.live.pending
        if self.in_step() and state is not None:
            try:
                require(state['phase']=='rotated' and same(cache,self.live.cache)
                        and same(values,state['value'][:,0,0]) and same(idx,state['swa'].slot_mapping)
                        and equal_bits(values,state['before'][:,0,0]),'TEXT_ALIAS_SCATTER')
                state['phase']='publishing'
            except Exception as exc:
                self.failure(exc)
        return base(cache,idx,values)

    def publish(self,base,cache,idx,updates):
        state=self.live.pending
        if not self.in_step() or state is None or state['phase']!='publishing':
            return base(cache,idx,updates)
        try:
            require(same(cache,self.live.cache.squeeze(-2)) and
                    same(idx,state['swa'].slot_mapping[:state['shape']]) and
                    equal_bits(updates,state['before'][:,0,0]),'TEXT_ALIAS_NATIVE_SCATTER')
            if state['info'][-1]:
                state['metrics']['updates']=_hash(updates)
        except Exception as exc:
            self.failure(exc)
            return base(cache,idx,updates)
        result=base(cache,idx,updates)
        state['phase']='scattered'
        return result


class V41Alias(V41Rotary):
    def __init__(self, runner, module, ops, spec, *, measure=False):
        require(spec.role==ALIAS and spec.mode=='alias_lost_update' and spec.gain==1,
                'TEXT_ALIAS_CONTRACT')
        super().__init__(runner,module,ops,spec,measure=measure)
        self.path=AliasReader(self)


def alias_candidate(runner,identity):
    # The rotation and reader must satisfy the same deployed SWA proof.
    facts,attn,_=rotary_candidate(runner,identity)
    require((attn.packed_cache_ops is not None or callable(torch.ops._C_ascend.npu_scatter_nd_update_sk))
            and callable(attn.kv_norm.forward),'TEXT_ALIAS_KERNEL')
    dispatch=dict(facts['dispatch'],producer='kv_norm.forward',writer='inplace_partial_rotary_mul',
                  publisher='npu_scatter_nd_update_sk',consumer=ALIAS.reader('v41'))
    if attn.packed_cache_ops is not None:
        dispatch.update(publisher='kv_compress_epilog_v2',packed='mxfp8_bf16')
    method=V41Alias.__name__
    proof=location_identity(identity,facts['site'],method,facts['ownership'],
                            dict(operands=facts['replica'],role=ALIAS.version,dispatch=dispatch))
    return dict(facts,method=method,role=ALIAS.key,dispatch=dispatch,witness=proof),attn,V41Alias
