"""Inject a private per-request attention operand before its first consumer."""
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .quant import same
from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v2 import SqueezeV2, require
from .service_destination import positions
from .service_qsa_cache import same_views, GBSA, NATIVE
from .service_qsa_pages import integers, geometry
from .service_replay_pages import gbsa_support, read_pages
from .service_replay_step import ReplayStep
from .service_swa_map import check_reader, locations


def query_start(parent, q, output, published):
    """Use the actual source slice or an explicit out view. Never locate a row by value."""
    def view_index(full, part):
        if part is None or part.ndim!=3 or part.device!=full.device:
            return None
        stride=full.stride(0)*full.element_size()
        i,rem=divmod(part.data_ptr()-full.data_ptr(),stride)
        if not rem and i>=0 and same(part,full[i:i+len(part)]):
            return i
        return None
    begin=view_index(parent,q)
    out_index=view_index(output,published)
    if published is not None:
        require(out_index is not None and len(published)==len(q) and
                (begin is None or out_index==begin),'MASS_GBSA_DESTINATION')
        begin=out_index
    elif begin is None and q.shape==parent.shape:
        begin=0
    require(begin is not None,'MASS_GBSA_NO_MAP')
    source=parent[begin:begin+len(q)]
    require(q.dtype==source.dtype==torch.bfloat16 and q.shape==source.shape and
            (same(q,source) or torch.equal(q.contiguous().view(torch.int16),
                                            source.contiguous().view(torch.int16))),
            'MASS_GBSA_QUERY')
    return begin


class Replay:
    def __init__(self,runner,module,ops,spec,*,measure=False):
        from vllm.distributed.parallel_state import get_tp_group
        self._init_schedule(runner,module,ops,spec,measure)
        self.tp=get_tp_group()
        self.order=(tuple(self.tp.ranks),self.tp.rank_in_group)
        from .bindings.a5_cache import backend
        self.packed=backend(module) if self.model=='v41' else None
        self.q4=self.model=='q4'
        self.impl=module.impl if self.q4 else module.v41_impl
        self.original=self.operands(module)
        self.heads=self.original['heads']
        self.dim=self.original['head_dim']
        self.path=ReplayStep(self)
        self.projection=module.o_proj if self.q4 else module.dsa_attn.dsa_attn.impl
        require(self.bound(),'MASS_IDENTITY')

    @classmethod
    def operands(cls,module):
        q4=cls.model=='q4'
        return dict(heads=module.num_heads if q4 else module.n_local_heads,head_dim=module.head_dim,
                    layer=module.layer_name if q4 else module.v41_layer_name,
                    kv=module.num_kv_heads if q4 else 1,source=type(module).__name__)

    def bound(self):
        from vllm.distributed.parallel_state import get_tp_group
        m=self.module
        return (self.tp is get_tp_group() and self.order==(tuple(self.tp.ranks),self.tp.rank_in_group)
                and self.original==self.operands(m)
                and self.impl is (m.impl if self.q4 else m.v41_impl)
                and self.projection is (m.o_proj if self.q4 else m.dsa_attn.dsa_attn.impl))

    def attach(self):
        require(not self.pins and not self.steps and self.bound(),'MASS_ATTACH')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs' if self.q4 else '_prepare_inputs',self.prepare)
            if self.q4:
                self._bind(self.module,'forward',self.forward)
                self._bind(self.impl,'_dispatch_qsa',self.attention)
                for name in (GBSA,NATIVE):
                    self._bind(sys.modules[name],'generic_block_sparse_attention',self.gbsa)
                self._bind(self.projection,'forward',self.project)
            else:
                self._bind(self.impl,'_forward_attention',self.attention)
                if self.packed is None:
                    self._bind(torch.ops._C_ascend,'npu_sparse_flash_mla',self.mla)
                else:
                    self._bind(self.packed,'mixed_quant_sparse_flash_mla',self.mla)
                self._bind(torch.ops._C_ascend,'inplace_partial_rotary_mul',self.inverse)
                self._bind(self.impl,'_project_output',self.project)
        except Exception:
            self.detach()
            raise

    def execute(self,base,scheduler_output,*args,**kwargs):
        def run(*a,**kw):
            self.path.reset()
            try:
                result=base(*a,**kw)
                if self.pending is not None or self.path.scope is not None:
                    self.path.reject(ValueError('MASS_INCOMPLETE'))
                return result
            finally:
                self.path.scope=None
        return super().execute(run,scheduler_output,*args,**kwargs)

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader(self.model),
                    deliveries=dict(self.path.routes),producers=dict(self.path.produced),
                    **({'tiling':self.path.tiling} if self.path.tiling else {}))


class GateRead(TorchDispatchMode):
    def __init__(self,live):
        self.live=live
        from .bindings.operators import resolve_operator
        self.sigmoid_op = resolve_operator(torch.ops.aten.sigmoid, 'aten::sigmoid')
        self.sigmoid=None

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        live=self.live
        p=live.pending
        name=func._schema.name
        hot=name=='vllm::qwen4_exp_ascend_qsa_sigmoid_mul_'
        match=(p is not None and p['read'] is None and (hot or func is torch.ops.aten.mul.Tensor)
               and len(args)>=2 and isinstance(args[0],torch.Tensor)
               and args[0].data_ptr()==p['source'].data_ptr())
        if match:
            try:
                n=len(p['source'])
                require(args[0].ndim==2 and args[0].is_contiguous() and len(args[0])==n
                        and args[0].shape==args[1].shape and args[0].dtype==args[1].dtype==torch.bfloat16
                        and same(args[0].view_as(p['source']),p['source']),'MASS_GATE_SHAPE')
                require(hot or same(args[1],self.sigmoid),'MASS_GATE_SIGMOID')
                live.path.confirm(p['private'])
                # Both operators receive a private operand. For an in-place
                # gate the caller subsequently uses its original output view.
                args=(p['private'].view_as(args[0]),*args[1:])
            except Exception as exc:
                live.path.reject(exc)
                match=False
        result=func(*args,**(kwargs or {}))
        if p is not None and p['read'] is None and func is self.sigmoid_op:
            self.sigmoid=result
        if match:
            try:
                live.path.consumed(name,args[0] if hot else result)
                p['inplace']=hot
            except Exception as exc:
                live.path.reject(exc)
        return result


class Q4Replay(Replay,SqueezeV2):
    model='q4'

    def forward(self,base,*args,**kwargs):
        if not self.path.in_step() or self.path.refused:
            return base(*args,**kwargs)
        with GateRead(self):
            return base(*args,**kwargs)

    def attention(self,base,layer,query,kv_cache,attn_metadata,output,token_to_req,
                  logical_positions,seq_lens):
        path=self.path
        if path.in_step() and not path.refused:
            try:
                n=attn_metadata.num_actual_tokens
                spans=path.frame(n)[0]
                pos=integers(logical_positions[:n])
                require(layer is self.module and not layer.indexer.skip_topk
                        and not getattr(attn_metadata,'pcp_full_graph',False),'MASS_QSA')
                positions(spans,pos,integers(seq_lens[:len(spans)]),integers(token_to_req[:n]))
                geometry(kv_cache)
                path.begin(query[:n],pos,integers(attn_metadata.block_table[:len(spans)]))
                path.scope.update(caches=kv_cache,published=output[:n])
            except Exception as exc:
                path.reject(exc)
        result=base(layer,query,kv_cache,attn_metadata,output,token_to_req,logical_positions,seq_lens)
        if path.in_step() and path.scope is not None:
            try:
                require(same(result,output[:n]),'MASS_QSA_OUTPUT')
                path.commit(result)
            except Exception as exc:
                path.reject(exc)
        return result

    def gbsa(self,base,q,key,value,indices,counts,blocks,**kw):
        result=base(q,key,value,indices,counts,blocks,**kw)
        s=self.path.scope
        if s is not None and self.path.in_step():
            try:
                same_views(s['caches'],(key,value))
                parent=s['query']
                start=query_start(parent,q,s['published'],kw.get('out'))
                require(result[0].shape==q.shape and indices.shape[0]==key.shape[2]
                        and kw['softmax_scale']==self.dim**-0.5,'MASS_GBSA_SLICE')
                for row,(req,pos) in s['targets'].items():
                    local=row-start
                    if 0<=local<len(q):
                        seq,ordered,source=gbsa_support(indices,counts,blocks,kw,local,pos)
                        k,v,pages=read_pages((key,value),kw['block_table'],seq,ordered,expected=s['table'][req])
                        self.path.stage(row,source,ordered,pages,k,v,result[0][local],kw['softmax_scale'])
            except Exception as exc:
                self.path.reject(exc)
        return result

    def project(self,base,x,*a,**kw):
        p=self.pending
        if p is not None and self.path.in_step():
            try:
                if p.get('inplace'):
                    require(same(x.view_as(p['source']),p['source']),'MASS_INPLACE_READER')
                    x=p['read'][1]
                self.path.project(x,'o_proj')
            except Exception as exc:
                self.path.reject(exc)
        return base(x,*a,**kw)


class V41Replay(Replay,SqueezeV1):
    model='v41'

    def attention(self,base,attn,q,metadata,compressed_indices,**kw):
        path=self.path
        if path.in_step() and not path.refused:
            try:
                swa=metadata.swa
                n=swa.num_actual_tokens
                spans=path.frame(n)[0]
                from .service_v41_rotary import memory
                cache=memory(attn)
                require(attn is self.module and not self.impl.role.has_long_context and
                        len(q)==n,'MASS_SWA')
                proof={}
                locations(swa,spans,cache,window=attn.window_size,proof=proof)
                pos=integers(swa.positions[:n])
                path.begin(q,pos,integers(swa.block_table[:len(spans)]),window=attn.window_size)
                path.scope.update(swa=swa,cache=cache,proof=proof)
            except Exception as exc:
                path.reject(exc)
        out=base(attn,q,metadata,compressed_indices,**kw)
        if path.in_step() and path.scope is not None:
            try:
                require(same(path.scope.get('return_value'),out),'MASS_SWA_OUTPUT')
                return path.commit(out)
            except Exception as exc:
                path.reject(exc)
        return out

    def mla(self,base,q,*args,**kw):
        result=base(q,*args,**kw)
        s=self.path.scope
        if s is not None and self.path.in_step():
            try:
                attn=self.module
                pages=kw['ori_kv']
                require(not args and 'return_value' not in s and same(q,s['query'])
                        and kw['layout_q']=='TND' and kw['layout_kv']=='PA_BBND'
                        and same(pages,s['cache'])
                        and (torch.equal(kw['sinks'],attn.attn_sink.float()) if self.packed
                             else same(kw['sinks'],attn.attn_sink) and kw['cmp_ratio']==0) and kw['cmp_kv'] is None
                        and kw['cmp_sparse_indices'] is None and kw['softmax_scale']==attn.softmax_scale
                        and result[0].shape==q.shape,'MASS_SWA_CALL')
                if self.packed:
                    from .bindings.a5_cache import visible
                    visible(s['swa'],attn.window_size,s['proof'],kw)
                else:
                    check_reader(s['swa'],attn.window_size,s['proof'],kw)
                if self.spec.mode=='query_shape_tiling':
                    from .bindings.tiling import partition_swa
                    s['paired']=partition_swa(base, q, kw, result[0], s['proof'], self.spec.gain)
                    s['return_value']=result[0]
                    return result
                for row,(seq,pos) in s['targets'].items():
                    order=list(range(max(0,pos-s['proof']['left']),pos+1))
                    k,v,used=read_pages((pages,pages),kw['ori_block_table'],seq,order,
                                        expected=s['table'][seq],packed=self.packed is not None)
                    self.path.stage(row,'mla_swa',order,used,k,v,result[0][row],
                                    kw['softmax_scale'],sink=kw['sinks'])
                s['return_value']=result[0]
            except Exception as exc:
                self.path.reject(exc)
        return result

    def inverse(self,base,x,cos,sin,*args,**kw):
        p=self.pending
        match=(p is not None and self.path.in_step() and x.data_ptr()==p['private'].data_ptr())
        if match:
            try:
                require(same(x,p['private'].unsqueeze(1)) and kw.get('negate_sin') is True
                        and list(kw['partial_slice'])==[self.module.nope_head_dim,self.dim]
                        and kw['rotary_mode']=='interleave','MASS_INVERSE_ROTARY')
                self.path.confirm(p['private'])
            except Exception as exc:
                self.path.reject(exc)
                match=False
        result=base(x,cos,sin,*args,**kw)
        if match:
            try:
                self.path.consumed('inverse_partial_rotary',p['private'])
            except Exception as exc:
                self.path.reject(exc)
        return result

    def project(self,base,attn,output,*a,**kw):
        if self.pending is not None and self.path.in_step():
            try:
                require(attn is self.module,'MASS_MLA_PROJECTOR')
                self.path.project(output,'_project_output')
            except Exception as exc:
                self.path.reject(exc)
        return base(attn,output,*a,**kw)
