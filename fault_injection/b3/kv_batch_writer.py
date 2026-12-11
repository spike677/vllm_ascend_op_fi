"""One real KV writer call, with separate request leases and exact row joins."""
import numpy as np
import torch
from .model_profile import stored
from .kv_request_rows import plan, require
from .kv_slot_ownership import check as check_ownership
from . import primitives


def token_rows(runtime, metadata, total, padded_total=None):
    from .contract_observer import request_rows
    rows=request_rows(runtime.runner)
    ids=rows.get('request_ids')
    require(rows.get('status')=='OBSERVED' and type(ids) is list
            and set(ids)==set(runtime.request_ids), 'C2_KV_PREPARED_REQUEST_SET')
    if rows.get('token_row_status')=='OBSERVED':
        require(rows['token_row_ranges'][ids[-1]][1]==total,'C2_KV_PREPARED_TOKEN_COUNT')
        return rows
    # Old runner CPU query starts are populated in actual InputBatch order.
    starts=stored(stored(runtime.runner,'query_start_loc'),'np')
    require(type(starts) is np.ndarray and starts.ndim==1 and starts.dtype.kind in 'iu'
            and len(starts)>=len(ids)+1,'C2_KV_CPU_QUERY_STARTS_UNPROVEN')
    starts=[int(v) for v in starts[:len(ids)+1]]
    require(starts[0]==0 and starts[-1]==total and
            all(a<b for a,b in zip(starts,starts[1:])), 'C2_KV_CPU_QUERY_PARTITION')
    lengths=stored(metadata,'actual_seq_lengths_q')
    # FIA can append dummy query rows after real InputBatch requests. They
    # are not requests and must never acquire a slot lease.
    padded_total=total if padded_total is None else padded_total
    require(type(lengths) is list and len(lengths)>=len(ids)
            and all(type(v) is int for v in lengths)
            and lengths[:len(ids)]==starts[1:]
            and stored(metadata,'num_actual_tokens')==total
            and type(padded_total) is int and padded_total>=total,
            'C2_KV_METADATA_ROW_JOIN')
    suffix=lengths[len(ids):]
    require(all(a<b<=padded_total for a,b in zip([total]+suffix,suffix)),
            'C2_KV_METADATA_PADDING_BOUNDARY')
    return dict(rows,token_row_status='OBSERVED',
                token_row_ranges={rid:[starts[i],starts[i+1]] for i,rid in enumerate(ids)})


def prepare(runtime,site,impl,binding):
    definition=runtime.recipe
    require(definition['kind']=='kv' and definition['handler']=='key_quant',
            'C2_KV_BATCH_VARIANT_ADAPTER_PENDING')
    bound=binding.arguments;key=bound['key'];value=bound['value']
    metadata=bound.get('attn_metadata');slots=bound.get('slot_mapping')
    if metadata is not None:
        count=stored(metadata,'num_actual_tokens')
        require(type(count) is int and count>0,'C2_KV_ACTUAL_TOKEN_COUNT')
        slots=stored(metadata,'slot_mapping')[:count]
    require(isinstance(slots,torch.Tensor) and slots.ndim==1 and slots.numel()>0,
            'C2_KV_SLOT_MAPPING_REQUIRED')
    total=slots.numel()
    require(key.ndim==3 and key.shape[0]>=total and value.shape[0]>=total,'C2_KV_OPERAND_ROWS')
    rows=token_rows(runtime,metadata,total,key.shape[0])
    cache=impl.key_cache
    chunks=plan(rows,runtime.kv_notices,site,cache,slots)
    required=0
    for chunk in chunks:
        notice=chunk['notice'];rid=chunk['request_id']
        require(sorted(notice['full_attention_layers'])==sorted(runtime.targets),'B3_KV_ENGINE_TARGETS_CHANGED')
        check_ownership(runtime.kv_ledger.entries,(site,rid),cache,chunk['slots'])
        old=runtime.kv_ledger.entries.get((site,rid))
        if old is not None:
            require(old['generation']==notice['request_generation'] and
                    old['identity']==runtime.kv_ledger.identity(cache),'B3_KV_REQUEST_OR_STORAGE_CHANGED')
            require(not old['slots'].intersection(chunk['slots']),'B3_KV_LATER_LEGAL_REWRITE_REFUSED')
        required+=len(chunk['slots'])*cache.shape[-2]*cache.shape[-1]*cache.element_size()
    require(runtime.kv_ledger.bytes+required<=runtime.kv_ledger.budget,'B3_KV_NEW_SLOT_BUDGET')
    pre=None
    if definition.get('scale_source')=='pre':
        pair=runtime.pre_rope.get(site)
        require(pair is not None and pair[0].data_ptr()==key.data_ptr() and pair[0].numel()==key.numel(),
                'B3_PRE_ROPE_WRITER_JOIN_UNPROVEN')
        pre=pair[1].reshape_as(key)
    replacement=key.clone()
    for chunk in chunks:
        a,b=chunk['row_start'],chunk['row_end']
        changed,valid=primitives.key_quant(key[a:b],granularity=definition['granularity'],
            format=definition['format'],pre_rope=pre[a:b] if pre is not None else None)
        # All request mappings are checked before any lease or fault write.
        require(bool((valid & chunk['mapping_valid']).item()),'C2_KV_BATCH_MAPPING_OR_SOURCE_INVALID')
        replacement[a:b]=changed
        chunk['producer']=key[a:b];chunk['replacement']=changed
        if runtime.acceptance_trace is not None:
            chunk['reference'],_=primitives.key_quant(key[a:b].detach().cpu(),
                granularity=definition['granularity'],format=definition['format'],
                pre_rope=pre[a:b].detach().cpu() if pre is not None else None)
    return chunks,cache,key,value,replacement


def call(runtime,site,impl,binding,original,method):
    index=runtime.indices[site]
    try:
        chunks,cache,key,value,replacement=prepare(runtime,site,impl,binding)
        from . import kv_trace
        for chunk in chunks:
            chunk['event']=(kv_trace.prepare(runtime,site,cache,chunk['slots'],chunk['notice'],
                chunk['producer'],chunk['replacement'],chunk['reference'])
                if runtime.acceptance_trace is not None else None)
    except ValueError as error:
        if runtime.failure is None:
            import json
            print('DCAT_C2_KV_PREWRITE_REFUSAL '+json.dumps(dict(
                site=site,frame=runtime.sequence,reason=str(error),
                request_ids=list(runtime.request_ids))),flush=True)
        runtime.failure=runtime.failure or str(error);runtime.counts[index,2].add_(1)
        return original(*binding.args,**binding.kwargs)
    # After this boundary failures retain the real leases and recovery evidence.
    for chunk in chunks:
        runtime.kv_ledger.capture(site,cache,chunk['slots'],chunk['notice'],chunk['mapping_valid'])
    runtime.kv_batch_frame_rows[site]=(runtime.sequence,tuple(c['request_id'] for c in chunks))
    runtime.pre_rope.pop(site,None)
    binding.arguments['key']=replacement
    runtime.call_ordinals[index]+=1;runtime.counts[index,0].add_(1)
    result=original(*binding.args,**binding.kwargs)
    from .effect_changes import observe
    total=sum(len(c['slots']) for c in chunks)
    observe(runtime,site,key[:total],replacement[:total],'key_writer_operand')
    for chunk in chunks:kv_trace.written(runtime,chunk['event'],cache,chunk['slots'])
    if method=='reshape_and_cache':result=(result[0],key,value,*result[3:])
    return result
