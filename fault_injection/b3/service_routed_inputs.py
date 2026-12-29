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
    def __init__(self, spec, site, proof, token, out, stream, protected, *, domain=None):
        require(UNITS[spec.mode] in ('producer','borrowed_input','consumer_scale')
                and (spec.mode!='shared_int8' or domain is not None),'EP_TEMP_MODE')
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
        spans=proof['spans']
        valid=set(range(len(ids)))
        start,stop=(site.start,site.stop) if domain is None else domain[:2]
        if domain is not None:
            origins=domain[2]
            valid={i for i,origin in enumerate(origins) if origin is not None}
            require(len(origins)==len(ids) and valid=={i for s in spans for i in range(s.start,s.stop)},
                    'EP_ORIGIN_DOMAIN')
        plan=proof['plan']
        if spans:
            self.rows=RoutedRows.from_dispatch(ids,ids,out.combine_metadata.expanded_row_idx,
                    out.group_list,spans,experts=site.experts,local_start=start,
                    allocation=len(out.hidden_states))
            self.batch=RoutedBatch.from_rows(self.rows,spans,len(ids))
        else:
            require(not valid,'EP_EMPTY_SCHEDULE')
            counts=out.group_list
            self.rows=RoutedRows(counts,counts.clone(),(),(),0,ids.numel())
            self.batch=RoutedBatch((),(),(),(),(),ids.numel(),len(ids))
        expected=tuple(i for i,(row,_) in enumerate(plan.local_order) if row in valid)
        require(self.rows.indices==expected and self.rows.source_rows==len(valid)
                and out.hidden_states.shape==(ids.numel(),site.hidden)
                and len(out.group_list)==stop-start,'EP_COUNT_DOMAIN')
        self.packet=(out.hidden_states,out.dynamic_scale)
        exclusive(self.packet,protected|{storage(x)})
        if self.producer:
            sources=(spans,origins) if spec.mode=='shared_int8' else None
            self.emission=Emission(self.batch,spec,x,self.packet,before_dispatch=True,sources=sources)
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
