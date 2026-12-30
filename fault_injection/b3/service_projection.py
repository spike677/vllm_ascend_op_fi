"""Additional approved QMM operand transforms on the same V1/V2 schedule join."""
from .service_catalogue import COMPUTE_MODES, FLOAT_COMPUTE
from dataclasses import dataclass
import math

import torch

from .primitives import activation_quant, transfer_scale, fixed_floor
from .service_persistent_write import Offset, linear_target
from .quant_squeeze import _layout, validate_spans
from .storage import DenseRegionSnapshot, Snapshot
from .service_snapshot_budget import OBJECT


@dataclass(frozen=True)
class Projection:
    mode: str
    gain: float = 1

    def __post_init__(self):
        gain = self.gain
        if type(gain) not in (int, float) or not math.isfinite(gain):
            raise ValueError("QMM_GAIN")
        if self.mode == "previous_scale":
            valid = type(gain) is int and gain == 1
        elif self.mode in ("previous", "floor_fixed", *COMPUTE_MODES):
            valid = gain == 1
        elif self.mode in ("saturation", "transfer"):
            valid = 0 < gain < 1
        elif self.mode in ("requant", "weight_scale"):
            valid = gain > 1
        elif self.mode == "weight":
            valid = type(gain) is int and 0 < gain <= 255
        else:
            raise ValueError("QMM_UNKNOWN_RECIPE")
        if not valid:
            raise ValueError("QMM_GAIN")


from .service_catalogue import CONTRACTS, PROJECTION

PROJECTIONS = {n: Projection(c.mode, c.gain) for n, c in CONTRACTS.items()
               if c.role == PROJECTION and c.mode not in ('shared_int8', 'requant_scale')}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def narrowed_packet(x, q, scales, spans, quantize):
    """Re-encode the narrowed valid rows with the actual producer, keeping padding verbatim."""
    _layout(x,q,scales)
    validate_spans(spans,len(x))
    codes,steps=q.clone(),scales.clone()
    changed=rounded=changed_requests=0
    for span in spans:
        sl=slice(span.start,span.stop)
        source=x[sl]
        narrow=source.half().to(source.dtype)
        new,scale=quantize(narrow)
        _layout(narrow,new,scale)
        codes[sl].copy_(new)
        steps[sl].copy_(scale.reshape_as(steps[sl]))
        rounded+=int((narrow!=source).sum())
        count=int((codes[sl]!=q[sl]).sum())+int((steps[sl]!=scales[sl]).sum())
        changed+=count
        changed_requests+=int(count>0)
    return codes,steps,dict(rows=sum(t.stop-t.start for t in spans),dynamic=True,
            rounded_elements=rounded,changed_elements=changed,changed_requests=changed_requests,
            product='npu_quant_matmul',producer='npu_dynamic_quant',cast='float16',unit='codes_and_scales')


def linear_compute(native, x, weight, spans, mode, *, q=None, scales=None, channels=None, columns=None,
                   bias=None, x2_offset=None):
    """Replace valid rows at a single linear consumer. Never unpack a packed kernel."""
    require(mode in COMPUTE_MODES and isinstance(native, torch.Tensor) and
            x.ndim==weight.ndim==native.ndim==2 and x.dtype==torch.bfloat16 and
            x.device==weight.device==native.device and len(x)==len(native) and
            native.dtype in (torch.bfloat16,torch.float16,torch.float32), 'LINEAR_COMPUTE')
    validate_spans(spans,len(x))
    k,n=x.shape[1],native.shape[1]
    cols=n if columns is None else columns
    require(type(cols) is int and 0<cols<=n and k>0,'LINEAR_COLUMNS')
    dynamic=q is not None
    if dynamic:
        require(mode!='input_fp16_cast','LINEAR_REQUIRES_NATIVE_QMM')
        _layout(x,q,scales)
        require(weight.shape==(k,n) and weight.dtype==torch.int8 and
                isinstance(channels,torch.Tensor) and channels.shape in ((n,),(1,n),(n,1)) and
                channels.device==x.device and channels.dtype in (torch.float32,torch.bfloat16,torch.float16),
                'LINEAR_W8')
    else:
        require(mode in FLOAT_COMPUTE and weight.dtype==torch.bfloat16 and weight.shape==(n,k)
                and scales is channels is None, 'LINEAR_BF16_ONLY')
    if bias is not None:
        require(isinstance(bias,torch.Tensor) and bias.device==x.device and
                bias.shape in ((n,), (1,n), (len(x),n)),'LINEAR_ADDEND_LAYOUT')
        if bias.numel()==n:
            bias=bias.reshape(n)
    if x2_offset is not None:
        require(dynamic and isinstance(x2_offset,torch.Tensor) and x2_offset.device==x.device and
                x2_offset.numel() in (1,n),'LINEAR_ZERO_POINT_LAYOUT')
        x2_offset=x2_offset.reshape(-1).expand(n)
    # Keep conversions local to a column tile, including NZ views.
    rows=max(s.stop-s.start for s in spans)
    boundary=mode=='fused_cast_boundary'
    tile=min(cols,256 if boundary else 1024)
    estimate=k*tile*weight.element_size()+8*n*len(x)+16*(rows*k+tile*(k+rows))
    if boundary:
        estimate+=8*rows*k+48*rows*tile
    fmt=2
    if weight.device.type=='npu':
        import torch_npu
        fmt=int(torch_npu.get_npu_format(weight))
        require(fmt in (2,29),'LINEAR_FORMAT')
    if dynamic:
        ws=channels.reshape(-1).float()
        # npu_quant_matmul multiplies by the supplied finite channel
        # coefficient, including the sign of an uncalibrated dummy scale.
        require(bool(torch.isfinite(ws).all()),'LINEAR_WEIGHT_SCALE')
    early=mode=='early_dequant'
    dtype=torch.float32 if boundary else torch.bfloat16 if early else torch.float16
    matched=0
    result=native.clone()
    counts=[]
    for span in spans:
        sl=slice(span.start,span.stop)
        if early or (boundary and dynamic):
            ts=scales[sl].reshape(-1,1)
            require(bool((torch.isfinite(ts).all() & (ts>=0).all()).item()),'LINEAR_TOKEN_SCALE')
            left=(q[sl].float()*ts).to(dtype)
        else:
            left=x[sl].to(dtype)
        for first in range(0,cols,tile):
            part=slice(first,min(first+tile,cols))
            right=weight[:,part] if dynamic else weight[part]
            if fmt==29:
                right=torch_npu.npu_format_cast(right.contiguous(),2)
            if not dynamic:
                right=right.t()
            if dynamic:
                right=right.float()
                if x2_offset is not None:
                    right=right-x2_offset[part].float()
                right=right*ws[part]
            add=None if bias is None else bias[part] if bias.ndim==1 else bias[sl,part]
            if add is not None and dynamic and not add.is_floating_point():
                # An INT32 accumulator bias is in the same units as the dot product.
                add=add.float()*ws[part]*ts
            if boundary:
                from .service_matmul_ops import fused_cast
                product,anchored=fused_cast(native[sl,part],left,right.float(),bias=add)
                matched+=anchored
                result[sl,part].copy_(product)
                continue
            product=torch.mm(left,right.to(dtype).contiguous())
            require(product.dtype==dtype,'LINEAR_PRODUCT_DTYPE')
            if add is not None:
                product=product.float()+add.float()
            result[sl,part].copy_(product)
        active=result[sl,:cols]
        require(bool(torch.isfinite(active).all().item()),'LINEAR_PRODUCT_NONFINITE')
        counts.append(int((active!=native[sl,:cols]).sum().item()))
    facts=dict(changed_elements=sum(counts),changed_requests=sum(c>0 for c in counts),
                       rows=sum(s.stop-s.start for s in spans),columns=cols,estimate_bytes=estimate,
                       product=str(dtype),dynamic=dynamic,bias=bias is not None,x2_offset=x2_offset is not None)
    if boundary:
        facts.update(split_k=k//2 if bias is None else None,late_matched=matched,early_cast='torch.bfloat16',
                     max_ulp=int(any(counts)),control='native_equals_late')
    return result,facts


def transform_projection(x, q, scale, spans, spec):
    _layout(x, q, scale)
    validate_spans(spans, len(q))
    mode = spec.mode
    require(mode != 'previous_scale', 'QMM_PREDECESSOR_REQUIRES_READER')
    if mode in ('weight', 'weight_scale'):
        return q, scale, None
    nq = q if mode == 'transfer' else q.clone()
    ns = scale.clone() if mode in ('saturation', 'transfer') else scale
    eligible = 0
    for run in spans:
        part = slice(run.start, run.stop)
        if mode in ('saturation', 'requant'):
            code, factor = activation_quant(x[part], scale[part], mode, gain=spec.gain)
            nq[part] = code
            if mode == 'saturation':
                ns[part] = factor
        elif mode == 'previous':
            if run.stop - run.start < 2:
                continue
            nq[run.stop-1].copy_(q[run.stop-2])
        elif mode == 'transfer':
            ns[part] = transfer_scale(scale[part], gain=spec.gain)
        elif mode == 'floor_fixed':
            nq[part] = fixed_floor(x[part], q[part], scale[part])
        else:
            raise ValueError('QMM_UNKNOWN_RECIPE')
        eligible += 1
    return nq, ns, None if eligible else 'NO_ADJACENT_TOKEN'


def projection_metrics(source, q, scale, nq, ns, spans, spec, persistent):
    if persistent is not None:
        return dict(changed=persistent.changed, before=[s.before_sha256 for s in persistent.changes],
                    during=persistent.sealed, writes=1)
    def valid(t):
        return torch.cat([t[r.start:r.stop] for r in spans], dim=0)
    before, after = valid(q), valid(nq)
    stats = dict(changed=int((before != after).sum().item()),
                 changed_scales=int((valid(scale) != valid(ns)).sum().item()),
                 changed_rows=int((before != after).any(dim=1).sum().item()))
    if spec.mode in ('saturation', 'requant'):
        stats.update(saturated=int(((after == -128) | (after == 127)).sum().item()),
                     saturated_before=int(((before == -128) | (before == 127)).sum().item()))
    if spec.mode == 'previous':
        stats['adjacent_pairs'] = sum(r.stop - r.start >= 2 for r in spans)
    if spec.mode == 'floor_fixed':
        x = valid(source).float() / valid(scale).float().reshape(-1, 1)
        stats.update(negative_trunc_difference=int(((x < 0) & (before != after) &
                     (after.float() != x.trunc().clamp(-128, 127))).sum().item()))
    return stats


class PersistentOperands:
    """Installed once under the controller's drain. Retain undo until exact release."""
    def __init__(self, module, spec):
        require(type(spec) is Projection and spec.mode in ('weight', 'weight_scale'), 'QMM_PERSISTENT_SPEC')
        self.module = module
        self.spec = spec
        self.mode = spec.mode
        self.changes = []
        self.sealed = []
        self.restored = []
        self.changed = []

    def operands(self):
        if self.mode == 'weight':
            return {'weight':self.module.weight}
        fields={'weight_scale':self.module.weight_scale}
        derived=getattr(self.module,'weight_scale_fp32',None)
        if derived is not None:
            fields['weight_scale_fp32']=derived
        return fields

    def prepare(self):
        """Capture every original before the controller can commit a set."""
        require(not (self.changes or self.sealed or self.restored or getattr(self,'prepared',None)),
                'QMM_ALREADY_PREPARED')
        fields=self.operands()
        if self.mode == 'weight':
            w=fields['weight']
            snap=Snapshot(w,OBJECT[self.mode])
            require(w.dtype == torch.int8 and snap.size == w.numel()
                    and w.storage_offset() == 0 and w.is_contiguous(), 'QMM_UNPADDED_NZ')
            require(snap.cpu or snap.witness.format in (2,29),'QMM_WEIGHT_IDENTITY')
            self.prepared=[snap]
        else:
            self._scale_target()
            self.prepared=[DenseRegionSnapshot(t,OBJECT[self.mode]) for t in fields.values()]
        self.before_write()

    def scale_regions(self,tensor):
        # Packed Q may have a different peak on each TP rank. Never propagate
        # that peak into replicated K/V columns.
        widths = getattr(self,'scale_widths',None)
        return (tensor,) if widths is None else tensor.split(widths)

    def _scale_target(self):
        base=self.scale_regions(self.module.weight_scale)
        fp=getattr(self.module,'weight_scale_fp32',None)
        derived=self.scale_regions(fp) if fp is not None else (None,)*len(base)
        parts=[linear_target(b,f,gain=self.spec.gain) for b,f in zip(base,derived,strict=True)]
        return parts[0] if len(parts)==1 else torch.cat(parts)

    def verify_undo(self):
        """A bad backup must never become the source of a write or a restore."""
        from hashlib import sha256
        for snap in self.prepared:
            saved=snap.saved
            if isinstance(saved,torch.Tensor):
                raw=saved.detach().contiguous().view(torch.uint8).cpu().numpy()
                size=raw.nbytes
            else:
                raw=saved
                size=len(raw)
            require(size==snap.size and sha256(raw).hexdigest()==snap.before_sha256,
                    'QMM_UNDO_DRIFT')

    def before_write(self):
        require(not self.changes and not self.sealed and self.prepared,'QMM_WRITE_STATE')
        self.check_owner()
        self.verify_undo()
        require(all(snap.digest()==snap.before_sha256 for snap in self.prepared),'QMM_SNAPSHOT_DRIFT')

    def check_owner(self):
        actual=list(self.operands().values())
        require(len(actual)==len(self.prepared) and all(t is snap.tensor for t,snap
                in zip(actual,self.prepared,strict=True)),'QMM_OWNER_CHANGED')

    def install(self):
        if not getattr(self,'prepared',None):
            self.prepare()
        else:
            self.before_write()
        if self.mode == 'weight':
            w = self.module.weight
            snap, = self.prepared
            require(w.dtype == torch.int8 and snap.size == w.numel()
                    and w.storage_offset() == 0 and w.is_contiguous(), 'QMM_UNPADDED_NZ')
            if snap.cpu:
                updated = Offset(8, self.spec.gain).target(w)
                require(torch.any(w != updated).item(), 'QMM_NO_CHANGE')
                self.changes.append(snap)
                self.changed.append(int((w != updated).sum().item()))
                w.copy_(updated)
            else:
                import ctypes
                witness = snap.witness
                # The original is used solely to validate the still-current
                # source and for undo. Compute from this synchronized live read.
                live = witness.read()
                require(witness.format in (2,29) and live == snap.saved, 'QMM_WEIGHT_IDENTITY')
                raw = torch.frombuffer(bytearray(live), dtype=torch.int8)
                del live
                updated = Offset(8, self.spec.gain).target(raw)
                require(updated.shape == raw.shape and torch.equal(updated, (raw.int()+self.spec.gain).clamp(-128,127).to(raw))
                        and torch.any(updated != raw).item(), 'QMM_WEIGHT_TRANSFORM')
                self.changed.append(int((raw != updated).sum().item()))
                payload = updated.numpy().tobytes()
                snap.check()
                require(witness.read() == snap.saved and len(payload) == snap.size, 'QMM_WEIGHT_BEFORE')
                self.changes.append(snap)
                code = witness.copy(snap.storage.data_ptr(), snap.size,
                                    ctypes.create_string_buffer(payload), snap.size, 1)
                require(not code, 'QMM_WEIGHT_WRITE')
                witness.stream.synchronize()
                require(witness.read() == payload, 'QMM_WEIGHT_BYTES')
        elif self.mode == 'weight_scale':
            target = self._scale_target()
            for snap in self.prepared:
                self.changes.append(snap)
                value = target.to(snap.tensor)
                self.changed.append(int((snap.tensor != value).sum().item()))
                snap.tensor.copy_(value)
                require(torch.equal(snap.tensor, value), 'QMM_SCALE_WRITE')
        else:
            raise ValueError('QMM_PERSISTENT_MODE')
        self.sealed = [snap.digest() for snap in self.changes]
        self.verify()

    def verify(self):
        require(self.sealed and [s.digest() for s in self.changes] == self.sealed, 'QMM_PERSISTENT_DRIFT')
        self.check_owner()

    def restore(self):
        if self.changes:
            self.check_owner()
            self.verify_undo()
        if self.sealed:
            self.verify()
        for snap in reversed(self.changes):
            self.restored.append(snap.restore())
        self.changes.clear()
        self.prepared=[]
