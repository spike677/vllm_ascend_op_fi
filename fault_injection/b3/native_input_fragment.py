"""C28 exact full-region source/target proofs, without constructing a fault."""
import torch
from .foundation_binding import require
from .native_region_probe import digest
from .native_row26_join import lease_chain


def mapping(source,target,actual_tokens):
    require(type(actual_tokens) is int and actual_tokens>0,'NATIVE20_ACTUAL_TOKENS')
    require(isinstance(source,torch.Tensor) and isinstance(target,torch.Tensor)
        and source.shape==target.shape and source.ndim==2 and source.shape[0]==actual_tokens
        and source.dtype==target.dtype==torch.bfloat16 and source.device==target.device
        and source.is_contiguous() and target.is_contiguous() and not target.requires_grad,
        'NATIVE20_WHOLE_REGION_LAYOUT')
    require(source.untyped_storage()._cdata!=target.untyped_storage()._cdata,'NATIVE20_SOURCE_TARGET_ALIAS')
    size=target.numel()*target.element_size();chunks=(size+(1<<20)-1)//(1<<20)
    require(chunks*2<=256 and size*2<=64<<20,'NATIVE20_REGION_BUDGET')
    return dict(rows=actual_tokens,shape=list(target.shape),dtype=str(target.dtype),bytes=size,
        source_sha256=digest(source),target_sha256=digest(target),chunks=chunks)


def reviewed_native_copy(events,target,proof,reader_sequence,source=None):
    require(events and all(e['sequence']<reader_sequence for e in events if e['method'] in ('acquire','copy'))
        and all(e['sequence']>reader_sequence for e in events if e['method'] in ('consumed','restore')),
        'NATIVE20_DQ_READ_RESTORE_ORDER')
    chain=lease_chain(events,target,proof['bytes'])
    require(chain['chunks']==proof['chunks'],'NATIVE20_CHUNK_COVERAGE')
    if source is not None:
        offset=source['offset']
        for e in events:
            if e['method']!='copy':continue
            t=e['source_before']['tensor'][0]
            require(t['storage_id']==source['storage_id'] and t['offset']==offset
                and t['dtype']==source['dtype']=='torch.bfloat16' and len(t['shape'])==1 and t['stride']==[1],
                'NATIVE20_ACTUAL_SOURCE_CHUNK')
            offset+=t['shape'][0]
        require((offset-source['offset'])*2==proof['bytes'],'NATIVE20_SOURCE_FULL_COVERAGE')
    return chain
