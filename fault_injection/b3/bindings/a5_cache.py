"""A5 mixed MLA. Independent token records, explicit index plane, joined first read."""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import sys
import torch

from .a5_device import require_edges
from .a5_float import raw,decode,encode,scales
from .interfaces import check
from ..quant import same


def backend(attn):
    obj=getattr(attn,'packed_cache_ops',None)
    if obj is None:
        return None
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.models.deepseek_v41 import mixed_quant_attention as pack
    from .linear import calls
    require_edges('get_dsv41_packed_cache_ops','unpack_dsa_forward_kv_cache')
    check(obj is DeviceOperator.get_dsv41_packed_cache_ops() is pack.MixedQuantPackedCacheOps
          and obj.write_attention_cache is pack.write_attention_cache and obj.qsmla is pack.qsmla
          and 'torch.ops._C_ascend.kv_compress_epilog_v2' in calls(obj.write_attention_cache)
          and 'ops.mixed_quant_sparse_flash_mla' in calls(obj.qsmla), 'TEXT_PACKED_READER')
    return pack.ops


def record_layout(width,kind,group=None):
    """FP8 or two FP4 lanes per byte, followed by one BF16 scale per group."""
    lanes={'win':1,'cmp':2}[kind]
    group=group if group is not None else (32 if lanes==1 else 16)
    check(type(group) is int and group>0 and group%lanes==0,'TEXT_PACKED_GROUP')
    stride=group//lanes+torch.bfloat16.itemsize
    check(width>0 and width%stride==0,'TEXT_PACKED_RECORD')
    return width//stride*(group//lanes),group


def plane(cache,kind='win',*,group=None):
    width=cache.size(-1)
    record_layout(width,kind,group)
    check(cache.ndim==4 and cache.shape[2]==1
          and cache.dtype in (torch.float8_e4m3fn,torch.uint8) and cache.stride(-1)==1
          and cache.stride(1)>=width and cache.stride(0)>=cache.shape[1]*cache.stride(1),
          'TEXT_PACKED_LAYOUT')
    return cache.view(torch.uint8)


def expand(records,kind,*,group=None):
    data,group=record_layout(records.size(-1),kind,group)
    check(records.dtype==torch.uint8,'TEXT_PACKED_RECORD')
    scale=scales(records[...,data:].contiguous().view(torch.bfloat16))
    return (decode(records[...,:data],kind=='cmp')*
            scale.repeat_interleave(group,-1)).to(torch.bfloat16)


def index_row(data,exponents,block,slot):
    check(data.ndim==4 and data.shape[2]==1 and data.size(-1)>0
          and data.shape[:2]==exponents.shape[:2] and 0<=block<len(data)
          and 0<=slot<data.shape[1] and data.device==exponents.device,'TEXT_INDEX_LAYOUT')
    factors=scales(exponents[block,slot]).reshape(1,-1)
    width=data.size(-1)*2
    check(factors.numel()>0 and width%factors.numel()==0,'TEXT_INDEX_LAYOUT')
    return decode(data[block,slot],True)*factors.repeat_interleave(width//factors.numel(),-1)


def visible(swa,window,proof,kw):
    from ..service_swa_map import _integers
    check(kw['layout_q']=='TND' and kw['layout_kv']=='PA_BBND' and kw['quant_mode']==1
          and kw['cmp_kv'] is None and kw['cmp_sparse_indices'] is None
          and kw['ori_block_table'].data_ptr()==swa.block_table.data_ptr()
          and kw['cu_seqlens_q'].data_ptr()==swa.query_start_loc.data_ptr()
          and kw['seqused_ori_kv'].data_ptr()==swa.seq_lens.data_ptr()
          and _integers(kw['seqused_ori_kv'][:swa.num_reqs])==proof['lengths']
          and _integers(kw['cu_seqlens_q'][:swa.num_reqs+1])==proof['boundaries'],
          'TEXT_PACKED_RANGE')
    for i,(a,pages) in enumerate(proof['live']):
        check(_integers(kw['ori_block_table'][i,a:a+len(pages)])==pages,'TEXT_PACKED_TABLE')
    n=swa.num_actual_tokens
    steps=swa.positions[:n].reshape(-1,1)
    ids=kw['ori_sparse_indices'][:n].reshape(n,-1)
    lengths=kw['ori_topk_length'][:n].reshape(n,1)
    check(ids.shape[1]==window and torch.equal(lengths,(steps+1).clamp_max(window)),
          'TEXT_PACKED_LENGTH')
    # Chunk over queries to avoid allocating a second prefill sized mask.
    axis=torch.arange(window,device=ids.device)
    batch=max(1,(1<<20)//(window*axis.element_size()))
    for a in range(0,n,batch):
        size=lengths[a:a+batch]
        expected=torch.where(axis<size,steps[a:a+batch]+1-size+axis,-1)
        check(torch.equal(ids[a:a+batch],expected),'TEXT_PACKED_NOT_CAUSAL')


def fingerprint(t):
    return sha256(raw(t).cpu().numpy().tobytes()).hexdigest()


@contextmanager
def replace(view,private,report):
    check(view.shape==private.shape and view.dtype==private.dtype
          and view.data_ptr()!=private.data_ptr(),'TEXT_PACKED_PRIVATE')
    saved=view.clone()
    before=fingerprint(saved)
    try:
        view.copy_(private)
        written=fingerprint(view)
        check(written==fingerprint(private),'TEXT_PACKED_WRITE')
        yield written!=before
    finally:
        try:
            view.copy_(saved)
            restored=fingerprint(view)
            check(restored==before,'PAGED_RESTORE')
        except Exception as exc:
            raise RuntimeError('PAGED_RESTORE') from exc
        report.update(before=before,written=written,restored=restored)


def mutation(mode,gain,rows,*,group=None,first=None):
    width,group=record_layout(rows.size(-1),'win',group)
    check(rows.ndim==2 and rows.size(0)==(3 if mode=='misdirect_kv' else 1),
          'TEXT_PACKED_SCOPE')
    working=rows.clone()
    values=expand(rows,'win',group=group)
    if mode=='misdirect_kv':
        check(len({fingerprint(r) for r in rows})==3,'TEXT_PACKED_DISTINCT')
        working[1].copy_(rows[2])
        working[2].copy_(rows[0])
    elif mode=='tail_column':
        check(0<gain<=width,'TEXT_PACKED_TAIL')
        working[0,width-gain:width].zero_()
    elif mode=='key_post_int4':
        from ..primitives import key_quant
        check(type(first) is int and 0<=first<width,'TEXT_PACKED_ROTARY')
        tail,_=key_quant(values[:,None,first:],granularity='token',format='integer',gain=gain)
        s=scales(rows[:,width:].contiguous().view(torch.bfloat16))
        working[:,first:width]=raw(encode(tail[:,0].float()/s.repeat_interleave(group,-1)[:,first:]))
    else:
        raise ValueError('TEXT_PACKED_MODE')
    expand(working,'win',group=group)
    return working


class PackedRead:
    def __init__(self,observer):
        self.observer=observer
        self.live=observer.live

    def publish(self,base,cache,values,slots,**kw):
        state=self.live.pending
        result=base(cache,values,slots,**kw)
        if self.observer.in_step() and state is not None and kw.get('quant_mode')=='mxfp8_bf16':
            try:
                expected=[b*self.live.cache.size(1)+j for b,j in state['coords']]
                group=kw['quant_group_size']
                width,_=record_layout(self.live.cache.size(-1),'win',group)
                check(state['phase']=='rotated' and width==self.live.module.head_dim
                      and cache.data_ptr()==self.live.cache.data_ptr()
                      and slots.tolist()==expected and kw['round_scale'] and kw['x_scale']==1.
                      and torch.equal(values.reshape(-1,width),state['value'].reshape(-1,width)),
                      'TEXT_PACKED_WRITER')
                state.update(phase='scattered',slots=expected,group=group,width=width)
            except Exception as exc:
                self.observer.failure(exc)
        return result

    def prepare(self,state,q,kw):
        live=self.live
        group,width=state['group'],state['width']
        cache=plane(live.cache,group=group)
        check(state['phase']=='reading' and same(q,state['query']) and
              same(live.cache,kw['ori_kv']) and kw['softmax_scale']==live.module.softmax_scale,
              'TEXT_PACKED_CALL')
        visible(state['swa'],live.module.window_size,state['proof'],kw)
        mode=live.spec.mode
        if mode not in ('tail_column','key_post_int4','misdirect_kv'):
            return []
        from ..service_admission import runner_api
        writes=[]
        active=set()
        for ordinal,span in enumerate(state['info'][0]):
            row=span.start
            if span.stop!=row+1:
                continue
            b,i=state['coords'][row]
            token=int(state['swa'].positions[row])
            seq=span.sequence
            if runner_api(live.runner)=='v2':
                idx=live.frame[0]['request_to_state_slot'][seq]
                prompt=int(live.runner.req_states.prompt_len.gpu[idx])
            else:
                prompt=int(live.runner.input_batch.num_prompt_tokens[ordinal])
            if token<prompt:
                continue
            if mode=='misdirect_kv':
                active.add(seq)
                prior=live.records.get(seq,[]) if seq not in live.fresh else []
                live.records[seq]=prior[-1:]+[(token,b,i,fingerprint(cache[b,i]))]
                if i<2 or len(prior)<2 or live.module.window_size<3:
                    continue
                if any(prior[-d][:3]!=(token-d,b,i-d) for d in (1,2)):
                    continue
                check(all(prior[-d][3]==fingerprint(cache[b,i-d]) for d in (1,2)),'PAGED_HISTORY')
            view=cache[b,(i-2 if mode=='misdirect_kv' else i):i+1,0]
            src=state['value'].reshape(-1,width)[row].float()
            restored=expand(view[-1:],'win',group=group)[0].float()
            s=scales(view[-1,width:].view(torch.bfloat16)).repeat_interleave(group)
            # E4M3FN half a subnormal step is 2**-10, independent of head size.
            check(bool(((src-restored).abs()<=src.abs()*0.066+s*2**-9).all()),'TEXT_PACKED_SOURCE')
            writes.append((view,mutation(mode,live.spec.gain,view,group=group,first=live.module.nope_head_dim)))
        if mode=='misdirect_kv':
            live.records={k:v for k,v in live.records.items() if k in active}
        return writes

    def consume(self,base,q,**kw):
        x=self.live
        state=x.pending
        if not self.observer.in_step() or state is None:
            return base(q,**kw)
        reports=[]
        stack=ExitStack()
        try:
            for tx in self.prepare(state,q,kw):
                report={}
                reports.append(report)
                changed=stack.enter_context(replace(*tx,report))
                state['metrics']['changed']=state['metrics'].get('changed',0)+int(changed)
        except Exception as exc:
            stack.close()
            if str(exc)=='PAGED_RESTORE':
                raise
            self.observer.failure(exc)
            return base(q,**kw)
        with stack:
            result=base(q,**kw)
        x.pending=None
        try:
            state['metrics'].setdefault('changed',0)
            if hasattr(x,'totals'):
                x.published=True
                x.totals.update(packed_reads=1,restored_slots=len(reports))
            if reports:
                state['metrics']['packed']=reports[0] if len(reports)==1 else reports
            self.observer.finish(state['info'],state['shape'],result[0],state['metrics'],state.get('source'))
            x.checked_bands+=1
        except Exception as exc:
            self.observer.failure(exc)
        return result
