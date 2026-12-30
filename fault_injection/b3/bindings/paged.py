"""Decode-only post-write window, for native BF16 paged K/V in eager mode."""
from contextlib import contextmanager, ExitStack
from functools import partial
from hashlib import sha256
import math

import torch

from ..service_projection import require
from .declarations import kv_partition
from .paged_agreement import _quantized, checked_bytes, decide, distinct, reason, row_bytes, snapshot
from .guards import recomputed


def validate_site(m, g, partition, branch=None, index=None):
    from .linear import method, calls
    a = m.attn.impl
    edges = calls(method(m, 'forward', ('positions','hidden_states')))
    gate = 'self.output_gate_proj' in edges
    if branch=='standard_attention_denominator':
        require(gate and 'torch.sigmoid' in edges and m.output_gate_proj is not None, 'PAGED_GATE')
    if branch=='direct_attention_denominator':
        require(not gate and getattr(m,'output_gate_proj',None) is None,'PAGED_DIRECT')
    if g.get('qk_scale_factor') is None:
        require(math.isclose(a.scale,g['head_dim']**-0.5,rel_tol=1e-6),'PAGED_SCALE')
    layer=getattr(m,'layer_idx',index)
    require({'self.attn','self.o_proj'} <= set(edges)
            and m.num_heads == partition['q'] and m.num_kv_heads == partition['kv']
            and a.num_heads == m.num_heads and a.num_kv_heads == m.num_kv_heads
            and a.head_size == g['head_dim'] and a.sliding_window ==
            (g.get('sliding_window') if g.get('sliding_window') and g['layer_types'][layer]=='sliding_attention' else None)
            and getattr(a,'sinks',None) is None and getattr(a,'alibi_slopes',None) is None
            and not getattr(a,'logits_soft_cap',None), 'PAGED_LAYOUT')
    from .a5_paged import selected
    if selected(a):
        return
    reader = calls(method(a,'forward_impl',('query','key','value','kv_cache','attn_metadata','output')))
    pa = calls(method(a,'forward_paged_attention',('query','attn_metadata','output')))
    fia = calls(method(a,'forward_fused_infer_attention',('query','attn_metadata','output')))
    require({'self.forward_paged_attention','self.forward_fused_infer_attention'} <= set(reader)
            and 'torch_npu._npu_paged_attention' in pa and 'self._get_fia_params' in fia
            and any(x.endswith('.npu_fused_infer_attention_score') for x in fia),
            'PAGED_READER')


def same(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and torch.equal(
        x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def digest(rows):
    h = sha256()
    for x in rows:
        h.update(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def head_copies(records, partition):
    """Discrete layout and persistent parameters only. No activation digests."""
    width = len(partition['replicas'])
    require(width > 0 and len(records) % width == 0 and
            all(len(set(records[i:i+width])) == 1 for i in range(0,len(records),width)),
            'QKV_PARAMETER_REPLICA_BYTES')


def pages(a):
    k, v = a.key_cache, a.value_cache
    require(k.ndim == 4 and k.shape == v.shape and k.dtype == v.dtype == torch.bfloat16
            and k.device == v.device and k.stride() == v.stride() and k.data_ptr() != v.data_ptr(),
            'PAGED_FORMAT')
    if getattr(a,'use_bnsd_kv_cache',False):
        k, v = k.transpose(1,2), v.transpose(1,2)
    require(k.shape[2:] == (a.num_kv_heads,a.head_size) and k.stride(-1) == 1, 'PAGED_AXES')
    return k, v


def addresses(table, length, size, blocks, slot, radius):
    require(size > 0 and length > 0 and 0 <= slot < blocks*size and (length-1)%size == slot%size
            and (length-1)//size < len(table), 'PAGED_SLOT')
    start = max(0,length-1-radius) if radius is not None else 0
    first = start//size
    ids = table[first:(length-1)//size+1].detach().cpu().tolist()
    require(ids and ids[-1] == slot//size and all(0 <= i < blocks for i in ids)
            and len(set(ids)) == len(ids), 'PAGED_BLOCKS')
    return start, ids


def gather(cache, ids, start, length):
    size = cache.shape[1]
    return torch.cat([cache[b] for b in ids])[start%size:start%size+length-start]


def proxy(query, k, v, scale, gain):
    """Repeat the first visible group's mass only in the denominator."""
    h,d = query.shape
    require(k.shape == v.shape and k.ndim == 3 and 0 < k.shape[0] and d == k.shape[-1]
            and h % k.shape[1] == 0 and math.isfinite(scale) and scale > 0 and gain > 0, 'PAGED_GQA')
    q = query.float().reshape(k.shape[1],-1,d)
    scores = (q @ k.float().permute(1,2,0)) * scale
    probs = scores.softmax(-1)
    normal = probs @ v.float().transpose(0,1)
    out = normal / (1 + probs[...,:gain].sum(-1,keepdim=True))
    require(torch.isfinite(out).all().item(),'PAGED_FINITE')
    return normal.reshape(h,d), out.reshape(h,d)


def changes(mode, gain, k, v, b, i):
    if mode == 'misdirect_kv':
        require(gain == 1 and i >= 2, 'PAGED_PREDECESSOR')
        old = [x[b,i-2:i+1].clone() for x in (k,v)]
        require(all(not same(r[a],r[c]) for r in old for a,c in ((0,1),(0,2),(1,2))),
                'PAGED_DISTINCT')
        return [(x[b,i-1:i+1], torch.stack((r[2],r[0]))) for x,r in zip((k,v),old)]
    if mode == 'tail_column':
        require(0 < gain < v.shape[-1], 'PAGED_TAIL')
        out = v[b,i].clone()
        out[..., -gain:] = 0
        return [(v[b,i],out)]
    require(mode == 'key_post_int4' and gain == 16, 'PAGED_MODE')
    # #14 audits exact BF16 bytes on the host. Use the same FP32 rounding
    # domain for this one row, including the sign of rounded zero.
    row = k[b,i].detach().cpu().float()
    step = row.abs().amax(-1,keepdim=True).clamp_min(1e-30)/(7*gain)
    return [(k[b,i], ((row/step).round().clamp(-7,7)*step).to(k.dtype).to(k.device))]


@contextmanager
def temporary(pairs):
    original = [(x,x.clone(),x.data_ptr()) for x,_ in pairs]
    try:
        for x,new in pairs:
            x.copy_(new)
        require(all(same(x,new) for x,new in pairs), 'PAGED_WRITE')
        yield any(not same(x,old) for x,old,_ in original)
        require(all(same(x,new) for x,new in pairs), 'PAGED_CONSUMER_WRITE')
    finally:
        failure = None
        for x,old,ptr in original:
            try:
                x.copy_(old)
                require(x.data_ptr()==ptr and same(x,old), 'PAGED_RESTORE')
            except Exception as exc:
                failure = failure or exc
        if failure is not None:
            raise RuntimeError('PAGED_RESTORE') from failure


class Paged:
    def page_hooks(self):
        self.page_history = {}
        if self.spec.mode in ('paged_blocksize_tiling','query_shape_tiling'):
            from .tiling import install as install_tiling
            return install_tiling(self)
        for path,m in self.items:
            a = m.attn.impl
            self._bind(m.attn,'forward',partial(self.capture,path))
            from .a5_paged import selected,install
            if selected(a):
                install(self,path,a)
            else:
                self._bind(a,'forward_impl',partial(self.published,path,a))
                self._bind(a,'_get_fia_params',partial(self.fia_params,a))
                self._bind(a,'forward_paged_attention',partial(self.paged_call,a))
            if self.role == 'attention_key_mass':
                if self.module.branch=='standard_attention_denominator':
                    self._bind(m.output_gate_proj,'forward',partial(self.sigmoid_input,path))
                self._bind(m.o_proj,'forward',partial(self.gated_read,path))

    def _reject(self, code, meta, agreement=None):
        self.rejected += 1
        self.stats.record('FAILED', error=code)
        if self.first_failure is None:
            self.first_failure = dict(code=code, **meta, agree=agreement)
            self.details['first_failure'] = self.first_failure
        self.page_history.clear()

    def capture(self,path,base,query,key,value,*args,**kwargs):
        if not self.active():
            return base(query,key,value,*args,**kwargs)
        previous = self.source
        self.source = (path,key,value) if previous is None else None
        try:
            result = base(query,key,value,*args,**kwargs)
            f = self.reader
            if f is not None:
                try:
                    require(same(result[0].reshape(-1),f['private'].reshape(-1)), 'PAGED_PROXY_OUTPUT')
                except Exception as exc:
                    f['error'] = reason(exc)
            return result
        finally:
            self.source = previous

    def fia_params(self,a,base,*args,**kwargs):
        result = base(*args,**kwargs)
        frame = self.reader if self.active() else None
        if frame is not None:
            try:
                k,v,size,blocks,lens = result
                require(frame['impl'] is a and frame['read'] is None and size == frame['size']
                        and k.data_ptr() == a.key_cache.data_ptr() and v.data_ptr() == a.value_cache.data_ptr()
                        and blocks.data_ptr() == frame['blocks'] and int(lens[0]) == frame['length'],
                        'PAGED_FIA_INPUTS')
                frame['read'] = 'fia'
            except Exception as exc:
                frame['error'] = reason(exc)
        return result

    def paged_call(self,a,base,query,attn_metadata,output):
        frame = self.reader if self.active() else None
        if frame is not None:
            try:
                require(frame['impl'] is a and frame['read'] is None and a.sliding_window is None
                        and attn_metadata.block_tables.data_ptr() == frame['blocks']
                        and int(attn_metadata.seq_lens[0]) == frame['length'], 'PAGED_PA_INPUTS')
                frame['read'] = 'pa'
            except Exception as exc:
                frame['error'] = reason(exc)
        return base(query,attn_metadata,output)

    def _plan(self, path, a, meta, diag, packet, tokens):
        mode = self.spec.mode
        part = kv_partition(self.g['num_attention_heads'],self.g['num_key_value_heads'],
                            len(self.module.tp),self.module.member)
        diag.update(partition=part, replicas=part['replicas'],
                    num_actual_tokens=int(meta.num_actual_tokens),
                    attn_state=getattr(meta.attn_state,'name',None),sliding_window=a.sliding_window)
        n = len(self.frame[1])
        if (not n or diag['num_actual_tokens'] != n or diag['attn_state'] != 'DecodeOnly'
                or any(t != 1 for t in self.frame[1].values())):
            return None
        # A single logical target per decode invocation. Rows are in prepared
        # order, which need not be the order of scheduler dictionary keys.
        spans = self.spans(n)
        require(len(spans)==n, 'PAGED_DECODE')
        if n > 1 and (spans[0].start,spans[0].stop) != (0,1):
            return None
        diag['requests'] = n
        snapshot(a,meta,diag,tokens)
        require(meta.causal and not getattr(meta,'uses_pcp_sharded_layout',False)
                and self.reader is None and self.source is not None and self.source[0] == path,'PAGED_DECODE')
        k,v = pages(a)
        length,slot = diag['seq_len'],diag['slot']
        size = k.shape[1]
        start,ids = addresses(meta.block_tables[0],length,size,len(k),slot,a.sliding_window)
        require(meta.block_tables.dtype in (torch.int32,torch.int64) and
                meta.slot_mapping.dtype in (torch.int32,torch.int64), 'PAGED_ADDRESS_DTYPE')
        b,i = divmod(slot,size)
        current = (k[b,i],v[b,i])
        require(all(same(x,y[0].reshape_as(x)) for x,y in zip(current,self.source[1:])), 'PAGED_PUBLISH')
        # Physical block IDs are local. Compare the logical request, time and
        # visibility. Cross-rank activation distances are telemetry only.
        if n>1 and mode!='first_key_mass':
            # Prefix sharing must not expose a transient write to a peer.
            lengths=getattr(meta,diag['length_source'])
            require(len(lengths)>=n and len(meta.block_tables)>=n, 'PAGED_PEERS')
            lens=[int(t) for t in lengths[1:n]]
            if any(t<=0 or t>size*meta.block_tables.shape[1] for t in lens):
                return None
            peers=meta.block_tables[1:n,:(max(lens)+size-1)//size].detach().cpu().tolist()
            if any(b in row[:(t+size-1)//size] for row,t in zip(peers,lens)):
                return None
        req = spans[0].sequence if n>1 else next(iter(self.frame[1]))
        packet['identity'] += (sha256(str(req).encode()).hexdigest(),n,length,start,size,a.sliding_window)
        packet['replicas'] = part['replicas']
        mass = mode == 'first_key_mass'
        if mode == 'misdirect_kv':
            prior = self.page_history.get(path, [])
            self.page_history[path] = prior[-1:] + [(req,length,slot,digest(current))]
            ready = i >= 2 and length-start >= 3 and len(prior) == 2 and all(
                prior[-j][:3] == (req,length-j,slot-j) for j in (1,2))
            if not ready:
                return None
            require(all(prior[-j][3] == digest((k[b,i-j],v[b,i-j])) for j in (1,2)), 'PAGED_HISTORY')
        packet['state'] = 'ready'
        scope = (k[b,i-2:i+1],v[b,i-2:i+1]) if mode=='misdirect_kv' else current
        if mass:
            scope = tuple(gather(x,ids,start,length) for x in (k,v))
        packet['shapes'] = tuple(tuple(t.shape) for t in scope)
        packet['dtypes'] = tuple(str(t.dtype) for t in scope)
        before = checked_bytes(scope)
        if mode == 'misdirect_kv':
            packet['distinct'] = distinct(scope)
        return dict(impl=a,size=size,blocks=meta.block_tables.data_ptr(),length=length,
                    path=path,read=None,k=k,v=v,b=b,i=i,start=start,ids=ids,
                    before=before,
                    scope=scope,mass=mass,diag=diag)

    def published(self,path,a,base,query,key,value,kv_cache,attn_metadata,output):
        meta = attn_metadata
        def native():
            return base(query,key,value,kv_cache,meta,output)
        if not self.active():
            return native()
        tp = self.module.tp
        mode,gain = self.spec.mode,self.spec.gain
        diag = dict(rank=tp[self.module.member],path=path,mode=mode,step=int(self.steps))
        packet = dict(rank=diag['rank'],identity=(path,mode,gain,self.steps),state='skip')
        f = None
        try:
            f = self._plan(path,a,meta,diag,packet,len(query))
        except Exception as exc:
            packet.update(error=reason(exc),diagnostic=diag)
        code, proof = decide(tp,'prepare',packet,f['before'] if f else b'')
        if code:
            if code != 'skip':
                self._reject(code,diag,proof)
            return native()

        # Keep the native call outside the validation handlers. A native
        # failure must propagate after rollback and must never be retried.
        preparation = proof
        before = f['before']
        stack = ExitStack()
        changed = False
        written = b''
        result = None
        called = False
        outcome = dict(packet)
        try:
            try:
                if not f['mass']:
                    pairs = changes(mode,gain,f['k'],f['v'],f['b'],f['i'])
                    changed = stack.enter_context(temporary(pairs))
                if before:
                    written = before if f['mass'] else checked_bytes(f['scope'])
                    require((written != before) == changed, 'PAGED_WRITE')
                    if mode == 'key_post_int4':
                        require(_quantized(before, written, f['k'].shape[-1]), 'PAGED_INT4_WRITE')
                        outcome['quantization_checked'] = True
            except Exception as exc:
                if str(exc)=='PAGED_DISTINCT':
                    outcome['state']='skip'
                else:
                    outcome.update(error=reason(exc),diagnostic=diag)
            code, proof = decide(tp,'write',outcome,written)
            if not code:
                self.reader = f
                called = True
                result = native()
        finally:
            self.reader = None
            try:
                stack.close()
            except Exception as exc:
                outcome.update(error=reason(exc),diagnostic=diag)

        restored = b''
        try:
            if before:
                check = (gather(x,f['ids'],f['start'],f['length']) for x in (f['k'],f['v'])) if f['mass'] else f['scope']
                restored = row_bytes(check)
                require(restored == before, 'PAGED_RESTORE')
            if called:
                require(f['read'] and not f.get('error') and a.key_cache.data_ptr()==f['k'].data_ptr()
                        and a.value_cache.data_ptr()==f['v'].data_ptr(), f.get('error','PAGED_READER_UNPROVEN'))
                if f['mass']:
                    normal,private = proxy(query[0],*f['scope'],a.scale,gain)
                    original = result[0].reshape_as(normal)
                    error = (original.float()-normal).abs().max().item()
                    require(error <= .05*(1+normal.abs().max().item()),'PAGED_RECOMPUTE')
                    f['private'] = private.to(result.dtype)
                    f['changed'] = not same(original,f['private'])
                    proposed = result.clone()
                    proposed[0].copy_(f['private'].reshape_as(result[0]))
        except Exception as exc:
            if outcome.get('error') != 'PAGED_RESTORE':
                outcome.update(error=reason(exc),diagnostic=diag)
        outcome['identity'] += (f['read'],)
        final, end = decide(tp,'restore',outcome,restored)
        if final == 'PAGED_RESTORE' or code == 'PAGED_RESTORE':
            self._reject('PAGED_RESTORE',diag,end if final=='PAGED_RESTORE' else proof)
            raise RuntimeError('PAGED_RESTORE')
        if code or final:
            if code!='skip' or final!='skip':
                self._reject(code or final,diag,proof if code else end)
            return result if called else native()
        previous = self.details.get(path,{})
        self.details[path] = detail = dict(reader=f['read'],size=f['size'],slot=diag['slot'],
            requests=diag['requests'],max_requests=max(diag['requests'],previous.get('max_requests',0)),
            source=diag['length_source'],lengths=diag['lengths'],mirror_drift=diag['mirror_drift'],
            drift_steps=previous.get('drift_steps',0)+int(bool(diag['mirror_drift'])),
            length=f['length'],first=f['start'],visible=f['length']-f['start'],window=a.sliding_window,
            heads=diag['partition'],restored=0 if f['mass'] else len(pairs))
        if before:
            metrics = ('max_abs','max_rel','max_ulp')
            observed = {stage:{k:v[k] for k in metrics}
                        for stage,v in (('prepare',preparation),('write',proof))}
            prior = previous.get('agreement',{})
            peaks = {k:max(prior.get(k,0), *(v[k] or 0 for v in observed.values())) for k in metrics}
            detail['agreement'] = dict(before=sha256(before).hexdigest(),read=sha256(written).hexdigest(),
                restored=sha256(restored).hexdigest(),scope='visible' if f['mass'] else 'affected',
                last=observed,quantization_checked=proof.get('quantization_checked',False),
                local_exact=True,**peaks)
            if len(packet['replicas']) > 1:
                self.counts['agreed'] += 1
        if f['mass']:
            detail['native_error'] = error
            self.reader = dict(path=path,private=f['private'],changed=f['changed'],diag=diag,ticket=packet)
            return proposed
        self.record(path,changed,published=1,consumed=1,restored=1)
        return result

    def sigmoid_input(self,path,base,*args,**kwargs):
        value = base(*args,**kwargs)
        if self.active() and self.reader is not None:
            f = self.reader
            try:
                require(f['path']==path and 'gate' not in f, 'PAGED_GATE_OWNER')
                f['gate'] = value[0][0].clone()
            except Exception as exc:
                f['error'] = reason(exc)
        return value

    def gated_read(self,path,base,x,*args,**kwargs):
        f = self.reader if self.active() else None
        if f is not None:
            self.reader = None
            try:
                require(not f.get('error') and f['path']==path,f.get('error','PAGED_READER'))
                if getattr(self.module,'branch',None)=='direct_attention_denominator':
                    require('gate' not in f and same(x[0],f['private'].reshape(-1)), 'PAGED_DIRECT_READER')
                else:
                    require('gate' in f and recomputed(x[0],f['gate'].sigmoid()*f['private'].reshape(-1)),
                            'PAGED_GATE_READER')
            except Exception as exc:
                f['ticket'].update(error=reason(exc),diagnostic=f['diag'])
            code, proof = decide(self.module.tp,'gate',f['ticket'])
            if code:
                self._reject(code,f['diag'],proof)
                f = None
        value = base(x,*args,**kwargs)
        if f is not None:
            self.record(path,f['changed'],published=1,consumed=1,gated=int('gate' in f),direct=int('gate' not in f))
        return value
