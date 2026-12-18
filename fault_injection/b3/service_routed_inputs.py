"""The two exposed W4A8 reads of a count-mode, masked EP dispatch.

The allocation includes non-local assignments. Only the prefix proved by
the inverse map is eligible. Neither fused activation internals nor expert
weights are writable through this adapter.
"""
from dataclasses import replace

import torch

from .service_expert_packets import Emission, RoutedBatch
from .service_projection_events import require, storage
from .service_projection_grouped import RoutedRows, ScaleRead
from .service_projection_plan import UNITS


def exclusive(pair, protected):
    q,s=pair
    require(storage(q)!=storage(s) and all(storage(t) not in protected
            and t.is_contiguous() and not t.requires_grad and t.storage_offset()>=0
            and (t.storage_offset()+t.numel())*t.element_size()<=t.untyped_storage().nbytes()
            for t in pair),'EP_PACKET_ALIAS')


class RoutedInput:
    """One dispatcher to its corresponding fused gate and terminal down GMM."""
    def __init__(self, spec, site, proof, token, out, stream, protected):
        require(UNITS[spec.mode] in ('producer','borrowed_input','consumer_scale')
                and spec.mode!='shared_int8','EP_TEMP_MODE')
        self.stream=stream
        self.site,self.spec=site,spec
        self.protected=protected
        self.events=[]
        self.pending=None
        self.producer=UNITS[spec.mode]=='producer'
        self.emission=None
        ids=token.topk_ids
        x=token.hidden_states
        require(token.routing.pertoken_scale is None and token.quant.dispatch_with_quant
                and not token.quant.is_mxfp and x.dtype==torch.bfloat16
                and x.shape==(len(ids),site.hidden) and out.dynamic_scale is not None
                and proof['md'] is out.combine_metadata and out.group_list_type==1,
                'EP_INPUT_SOURCE')
        self.rows=RoutedRows.from_dispatch(ids,ids,out.combine_metadata.expanded_row_idx,
                out.group_list,proof['spans'],experts=site.experts,local_start=site.start,
                allocation=len(out.hidden_states))
        require(self.rows.indices==tuple(range(len(proof['plan'].local_order)))
                and self.rows.source_rows==len(ids)
                and out.hidden_states.shape==(ids.numel(),site.hidden)
                and len(out.group_list)==site.stop-site.start,'EP_COUNT_DOMAIN')
        self.batch=RoutedBatch.from_rows(self.rows,proof['spans'],len(ids))
        self.packet=(out.hidden_states,out.dynamic_scale)
        exclusive(self.packet,protected|{storage(x)})
        if self.producer:
            self.emission=Emission(self.batch,spec,x,self.packet,before_dispatch=True)
            self.packet=self.emission.pair
            out=replace(out,hidden_states=self.packet[0],dynamic_scale=self.packet[1])
        self.out=out

    def apply(self, op, args, kw, fused, current_stream):
        require(self.pending is None and len(self.events)==(0 if fused else 1)
                and current_stream()==self.stream,'EP_READ_SEQUENCE')
        exclusive(self.packet,self.protected)
        role='w13' if fused else 'w2'
        reader=ScaleRead(self.rows,self.spec,self.site.module,role,self.packet,self.stream,
                         batch=self.batch,emission=self.emission,
                         opaque=not fused and self.producer,terminal=not fused)
        self.pending=reader
        out,event=reader.invoke(op,args,kw,fused=fused,current_stream=current_stream)
        require(reader.completed and not reader.unverified,'EP_READER_INCOMPLETE')
        self.pending=self.emission=None
        self.events.append(event)
        self.packet=tuple(out) if fused else None
        return out
