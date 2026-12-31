"""Bind raw attention output and the first residual merge on one unsharded step."""
import sys

import torch

from .quant import same
from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v2 import SqueezeV2, require
from .service_destination_read import ResidualRead
from .service_destination_site import owners, COMBINE, HC, OWNER
from .service_mlp import hc_channels
from .service_qsa_pages import integers


def positions(spans, pos, lengths, ids=None):
    require(len(lengths)==len(spans) and len(pos)==spans[-1].stop,'DESTINATION_POSITIONS')
    for i,s in enumerate(spans):
        first=lengths[i]-(s.stop-s.start)
        require(first>=0 and pos[s.start:s.stop]==list(range(first,lengths[i]))
                and (ids is None or ids[s.start:s.stop]==[i]*(s.stop-s.start)),
                'DESTINATION_SEQUENCE')


class Destination:
    def __init__(self,runner,module,ops,spec,*,measure=False,site=None):
        from vllm.distributed.parallel_state import get_tp_group
        self._init_schedule(runner,module,ops,spec,measure)
        self.tp=get_tp_group()
        self.group=(tuple(self.tp.ranks),self.tp.rank_in_group)
        self.q4=self.model=='q4'
        if self.q4 and site is None:
            from .service_qsa_input import declared_path
            site=declared_path(spec.role,OWNER)
        self.site,self.layer,self.impl,self.reader=owners(runner,self.q4,site)
        self.width=runner.vllm_config.model_config.hf_text_config.hidden_size
        self.channels=hc_channels(self.reader,self.q4,self.width)
        self.heads=module.num_heads if self.q4 else module.n_local_heads
        self.dim=module.head_dim
        self.before=self.operands(module)
        self.path=ResidualRead(self)
        self.post_op=None if self.q4 else torch.ops._C_ascend.npu_hc_post.default
        require(self.bound(),'DESTINATION_BINDING')

    @classmethod
    def operands(cls,module):
        q4=cls.model=='q4'
        return dict(heads=module.num_heads if q4 else module.n_local_heads,
                    head_dim=module.head_dim,source=type(module).__name__,
                    layer=module.layer_name if q4 else module.v41_layer_name)

    def bound(self):
        from vllm.distributed.parallel_state import get_tp_group
        path,layer,impl,reader=owners(self.runner,self.q4,self.site+'.self_attn')
        return (get_tp_group() is self.tp and self.group==(tuple(self.tp.ranks),self.tp.rank_in_group)
                and path==self.site and self.layer is layer and layer.self_attn is self.module
                and self.impl is impl and self.reader is reader and self.before==self.operands(self.module)
                and hc_channels(reader,self.q4,self.width)==self.channels
                and (not layer.use_hc_sequence_parallel if self.q4 else
                     not layer.use_sequence_parallel))

    def attach(self):
        require(not self.pins and not self.steps and self.bound(),'DESTINATION_ATTACH')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs' if self.q4 else '_prepare_inputs',self.prepare)
            if self.q4:
                self._bind(self.layer.attn_hyper_connection,'combine_and_mix',self.path.start)
                self._bind(self.impl,'_dispatch_qsa',self.attention)
                self._bind(self.reader,'combine_and_mix',self.path.reader)
                for name in COMBINE:
                    self._bind(sys.modules[HC],name,self.path.combine)
            else:
                self._bind(self.layer,'hc_pre',self.path.start)
                self._bind(self.impl,'_forward_attention',self.attention)
                self._bind(self.layer,'hc_post',self.path.reader)
        except Exception:
            self.detach()
            raise

    def execute(self,base,scheduler_output,*args,**kwargs):
        def invoke(*a,**kw):
            self.path.finished=False
            self.path.refused=bool(self.first_failure)
            out=base(*a,**kw)
            if self.pending is not None:
                self.path.failure(ValueError('DESTINATION_MISSING_READER'))
            return out
        return super().execute(invoke,scheduler_output,*args,**kwargs)

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader(self.model),
                    deliveries=dict(self.path.routes))


class Q4Destination(Destination,SqueezeV2):
    model='q4'

    def attention(self,base,layer,query,kv_cache,attn_metadata,output,token_to_req,
                  logical_positions,seq_lens):
        result=base(layer,query,kv_cache,attn_metadata,output,token_to_req,logical_positions,seq_lens)
        if self.path.active():
            try:
                n=attn_metadata.num_actual_tokens
                info=self.path.frame(n)
                plan=getattr(attn_metadata,'qsa_request_plan',None)
                require(layer is self.module and same(result,output[:n]) and
                        (plan is None or plan.covered_rows==n)
                        and not getattr(attn_metadata,'pcp_full_graph',False),'DESTINATION_QSA')
                positions(info[0],integers(logical_positions[:n]),integers(seq_lens[:len(info[0])]),
                          integers(token_to_req[:n]))
                self.path.save(result,info,dict(boundary='_dispatch_qsa',plan=plan is not None,
                                               stage='before_gate'))
            except Exception as exc:
                self.path.failure(exc)
        return result


class V41Destination(Destination,SqueezeV1):
    model='v41'

    def attention(self,base,attn,q,metadata,compressed_indices,**kw):
        result=base(attn,q,metadata,compressed_indices,**kw)
        if self.path.active():
            try:
                swa=metadata.swa
                n=swa.num_actual_tokens
                info=self.path.frame(n)
                count=len(info[0])
                require(n==info[1] and attn is self.module and count==swa.num_reqs and not self.impl.role.has_long_context
                        and integers(swa.query_start_loc[:count+1])==[0]+[s.stop for s in info[0]],
                        'DESTINATION_SWA')
                positions(info[0],integers(swa.positions[:n]),integers(swa.seq_lens[:count]))
                self.path.save(result,info,dict(boundary='_forward_attention',stage='before_inverse_rope'))
            except Exception as exc:
                self.path.failure(exc)
        return result
