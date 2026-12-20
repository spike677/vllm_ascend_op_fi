"""Mistaken delivery of raw attention values to one live residual channel.

The caller identifies the same unsharded token axis on both boundaries. This
operation supplies a private argument to the actual reader. It never changes
a kernel output pointer or the backing store of the original residual.
"""
import torch

from .quant_squeeze import validate_spans
from .quant_squeeze_v2 import _hash, require


def capture(source, spans, *, channels, width, heads, head_dim):
    """Keep whole local heads before the normal gate or inverse rotation."""
    require(all(type(v) is int and v > 0 for v in (channels,width,heads,head_dim))
            and width >= head_dim, 'DESTINATION_GEOMETRY')
    require(isinstance(source,torch.Tensor) and source.ndim==3
            and source.shape[1:]==(heads,head_dim) and source.dtype==torch.bfloat16,
            'DESTINATION_SOURCE')
    validate_spans(spans,len(source))
    require(sum(s.stop-s.start for s in spans)==len(source),'DESTINATION_ROW_GAP')
    take=min(heads,width//head_dim)
    # A view would follow an in-place gate. Never slice across token boundaries.
    saved=source[:,:take,:].detach().clone(memory_format=torch.contiguous_format)
    require(torch.isfinite(saved).all().item(),'DESTINATION_SOURCE_NONFINITE')
    return Captured(saved,tuple(spans),channels,width,heads)


class Captured:
    def __init__(self, saved, spans, channels, width, heads):
        self.saved=saved
        self.spans=spans
        self.channels=channels
        self.width=width
        self.heads=heads

    def operand(self,residual,spans,*,channel,sample=False,physical_rows=None):
        source=self.saved
        require(source is not None,'DESTINATION_REUSED_SOURCE')
        self.saved=None
        n,take,head_dim=source.shape
        cols=take*head_dim
        rows=n if physical_rows is None else physical_rows
        require(type(rows) is int and n<=rows,'DESTINATION_PHYSICAL')
        require(tuple(spans)==self.spans and type(channel) is int
                and 0<=channel<self.channels,'DESTINATION_ROW_OWNER')
        require(isinstance(residual,torch.Tensor) and residual.dtype==torch.bfloat16
                and residual.device==source.device and residual.is_contiguous()
                and residual.shape in ((rows,self.channels,self.width),(rows,self.channels*self.width)),
                'DESTINATION_RESIDUAL')
        flat=residual.view(rows,-1)
        start=channel*self.width
        end=start+cols
        before=flat[:n,start:end]
        replacement=source.view(n,cols)
        require(torch.isfinite(before).all().item(),'DESTINATION_RESIDUAL_NONFINITE')
        private=residual.detach().clone()
        delivered=private.view(rows,-1)
        delivered[:n,start:end].copy_(replacement)
        # Compare BF16 bit patterns including signed zeros. The changed metric
        # counts numerical differences only.
        as_bits=lambda t: t.contiguous().view(torch.int16)
        require(torch.equal(as_bits(delivered[:n,start:end]),as_bits(replacement))
                and (n==rows or torch.equal(as_bits(flat[n:]),as_bits(delivered[n:])))
                and all(torch.equal(as_bits(flat[:,a:b]),as_bits(delivered[:,a:b]))
                        for a,b in ((0,start),(end,flat.shape[1])) if b>a),
                'DESTINATION_COPY')
        changed=(replacement!=before)
        count=int(changed.sum().item())
        fields=dict(changed=count,changed_rows=int(changed.any(dim=1).sum().item()),
                    valid_rows=n,channel=channel,channels=self.channels,width=self.width,
                    heads=self.heads,selected_heads=take,head_dim=head_dim,columns=cols,
                    untouched=rows*flat.shape[1]-n*cols,original_written=False,
                    producer_pointer_changed=False)
        if sample:
            fields.update(residual=_hash(residual),source=_hash(replacement),argument=_hash(private),
                          spans=[[s.start,s.stop] for s in spans],
                          by_span=[int(changed[s.start:s.stop].sum().item()) for s in spans])
        return private,fields
