"""Opt-in expert code fault. Only the first physical W13 tile of each local expert.

The undo image is per owner. No caller-supplied pointer, selector, shape or offset.
"""
from hashlib import sha256
from types import SimpleNamespace

import torch
import threading

from ..quant_squeeze_v2 import require, SqueezeV2
from ..service_admission import location_identity
from ..service_catalogue import PROJECTION, ROUTING, BIT_COMMAND
from ..service_expert_code_write import _WeightBlocks, CODE_BLOCK_BYTES
from ..service_snapshot_budget import OBJECT, BUDGET
from .config import settings

_SCHEMES = {'AscendW4A8DynamicFusedMoEMethod': ('W4A8_DYNAMIC', 4),
            'AscendW8A8DynamicFusedMoEMethod': ('W8A8_DYNAMIC', 8)}
_READERS = ('apply_gmm1', 'apply_gmm1_act_quant')


def digest(values):
    h = sha256()
    for value in values:
        h.update(value)
    return h.hexdigest()


def source(layer):
    algorithm = layer.quant_method.quant_method
    require(type(algorithm).__name__ in _SCHEMES, 'EXPERT_CODE_SCHEME')
    fmt, bits = _SCHEMES[type(algorithm).__name__]
    require(not getattr(algorithm, 'use_expert_weight_list', False)
            and not getattr(layer, 'dynamic_eplb', False)
            and not getattr(layer, 'global_redundant_expert_num', 0), 'EXPERT_CODE_LAYOUT')
    w = layer.w13_weight
    weights = algorithm._get_mlp_weights(layer)
    require(len(weights[0]) == 1 and weights[0][0] is w and w.ndim == 3 and w.shape[0] > 0
            and w.dtype == (torch.int32 if bits == 4 else torch.int8), 'EXPERT_CODE_STORAGE')
    return algorithm, fmt, bits, w


class Tiles:
    def __init__(self, weight, bits):
        self.size = weight.numel() * weight.element_size()
        self.weight = weight
        self.bits = bits
        self.io = _WeightBlocks(weight, SimpleNamespace(bits=bits), self.size)
        stride = self.size // weight.shape[0]
        require(stride >= CODE_BLOCK_BYTES and stride % CODE_BLOCK_BYTES == 0,
                'EXPERT_CODE_STRIDE')
        self.offsets = tuple(range(0, self.size, stride))
        size = len(self.offsets) * CODE_BLOCK_BYTES
        require(size <= min(OBJECT['weight'], BUDGET['weight']), 'EXPERT_BITS_BUDGET')
        self.budget = dict(recovery='BOUNDED_SNAPSHOT', within_scope=True, bytes=size,
                           backing=self.size, stride=stride, regions=len(self.offsets),
                           bytes_per_expert=CODE_BLOCK_BYTES)
        self.original = self.read()
        self.before = digest(self.original)
        self.changed = []
        self.restored = []

    def read(self):
        if self.io.reader is None:
            flat = self.io.flat.view(torch.uint8)
            return tuple(flat[i:i+CODE_BLOCK_BYTES].numpy().tobytes() for i in self.offsets)
        return tuple(self.io.reader._copy_to_host(i,CODE_BLOCK_BYTES) for i in self.offsets)

    def install(self):
        require(not self.changed and self.read() == self.original, 'EXPERT_CODE_CHANGED')
        table = bytes(i ^ 1 for i in range(256))
        for offset, old in zip(self.offsets, self.original, strict=True):
            new = old.translate(table)
            self.changed.append((offset,old,new))
            self.io.write(offset,old,new)
        self.written = digest(self.read())
        require(self.written == digest(row[2] for row in self.changed) != self.before,
                'EXPERT_CODE_READBACK')

    def restore(self):
        seen = self.read()
        for i in reversed(range(len(self.changed))):
            offset,old,new = self.changed[i]
            if seen[i] == old:
                continue
            require(seen[i] == new, 'EXPERT_CODE_FOREIGN_CHANGE')
            self.io.write(offset,new,old)
        final = self.read()
        require(final == self.original and digest(final) == self.before, 'EXPERT_CODE_RESTORE')
        self.restored = [dict(before_sha256=self.before,restored_sha256=digest(final),
                              field='w13_weight',bytes=self.budget['bytes'])]


def candidate(runner, identity):
    from ..service_model_manifest import service
    from .linear import calls, method
    require(settings() and BIT_COMMAND in settings().permit
            and 'expert_codes' in identity['roles'][PROJECTION.key]['adapters'], 'EXPERT_CODE_SCOPE')
    document = service().release.native_document
    group, = [g for g in document['projection']['binding_groups'] if 'experts' in g['roles']]
    paths = identity['roles'][ROUTING.key]['paths']
    path = paths[0]
    layer = runner.model.get_submodule(path)
    scheme, fmt, bits, weight = source(layer)
    require(fmt in group['formats'] and type(scheme).__module__.startswith('vllm_ascend.quantization.'),
            'EXPERT_FORMAT_NOT_DECLARED')
    for key in _READERS:
        require('self._get_mlp_weights' in calls(method(scheme,key,('mlp_compute_input',))),
                'EXPERT_CODE_CONSUMER')
    cfg = runner.vllm_config.model_config.hf_text_config
    members = identity['ep'] or [identity['rank']]
    ep = len(members)
    parts = 1 if identity['ep'] else len(identity['tp'])
    count = cfg.n_routed_experts // ep
    inner = cfg.moe_intermediate_size // parts
    factor = 8 if bits == 4 else 1
    require(count*ep == cfg.n_routed_experts and inner*parts == cfg.moe_intermediate_size
            and tuple(weight.shape) == (count,cfg.hidden_size,2*inner//factor)
            and tuple(layer.w2_weight.shape) == (count,inner,cfg.hidden_size//factor)
            and layer.w2_weight.dtype == weight.dtype and weight.device == layer.w13_weight_scale.device
            and layer.w13_weight_scale.shape[0] == count, 'EXPERT_CODE_SHARD')
    tiles = Tiles(weight,bits)
    owner = dict(member=members.index(identity['rank']), experts=count, ep=ep,
                 shape=list(weight.shape), bits=bits, encoding=fmt)
    witness = location_identity(identity,path,ExpertCodes.__name__,owner,dict(
        before=tiles.before, budget=tiles.budget, readers=_READERS))
    return dict(site=path,method=ExpertCodes.__name__,role=PROJECTION.key,branch='expert_codes',
                ownership=owner,witness=witness,budget=tiles.budget,
                dispatch=dict(encoding=fmt,readers=list(_READERS))), layer, ExpertCodes


class ExpertCodes(SqueezeV2):
    expert_bits = True

    @staticmethod
    def operands(module):
        _, fmt, bits, weight = source(module)
        t = Tiles(weight,bits)
        return dict(format=fmt,sha256=t.before,bytes=t.budget['bytes'],shape=list(weight.shape))

    def __init__(self,runner,module,ops,spec,*,measure=False):
        self.runner,self.module,self.spec = runner,module,spec
        self.scheme,self.encoding,self.bits,self.weight = source(module)
        self.thread = self.pending = self.frame = self.persistent = self.first_failure = None
        self.pins = []
        self.hits = self.rejected = self.skips = self.rows = 0

    def bound(self):
        return (self.module.w13_weight is self.weight and
                self.module.quant_method.quant_method is self.scheme)

    def lease(self):
        return Tiles(self.weight,self.bits)

    def execute(self,base,scheduler_output,*args,**kwargs):
        self.thread = threading.get_ident()
        try:
            return base(scheduler_output,*args,**kwargs)
        finally:
            self.thread = None

    def attach(self):
        self._bind(self.runner,'execute_model',self.execute)
        for key in _READERS:
            self._bind(self.scheme,key,self.read)

    def read(self,base,*args,**kwargs):
        item = args[0] if args else kwargs.get('mlp_compute_input')
        if self.thread != threading.get_ident() or getattr(item,'layer',None) is not self.module:
            return base(*args,**kwargs)
        proof = None
        try:
            require(self.bound() and source(self.module)[3] is self.weight, 'EXPERT_CODE_REBOUND')
            counts = item.group_list
            require(counts.numel() == self.weight.shape[0] and item.group_list_type in (0,1),
                    'EXPERT_CODE_GROUPS')
            proof = int(counts.sum().item() if item.group_list_type == 1 else counts[-1].item())
            require(proof >= 0, 'EXPERT_CODE_ROWS')
        except Exception as exc:
            self.rejected += 1
            self.first_failure = self.first_failure or str(exc)[:180]
        result = base(*args,**kwargs)
        if proof == 0:
            self.skips += 1
        if proof:
            self.hits += 1
            self.rows += proof
        return result

    def report(self):
        lease = self.persistent
        steps = self.hits + self.skips + self.rejected
        counts = dict(attempts=steps,consumed=steps-self.rejected,hits=self.hits,
                      skips=self.skips,failed=0)
        return dict(idle=not self.pins,pins=len(self.pins),attempts=counts,steps=steps,
                    mode=self.spec.mode,readers=self.hits,
                    persistent_writes=int(bool(lease and lease.changed)),
                    idle_calls=getattr(self,'idle_calls',0),persistent_sha256=[lease.written] if lease and hasattr(lease,'written') else [],
                    hits=self.hits,rows=self.rows,rejected=self.rejected,failed=self.rejected,
                    encoding=self.encoding,bits=self.bits,first_failure=self.first_failure,
                    before=getattr(lease,'before',None),written=getattr(lease,'written',None),
                    restored=getattr(lease,'restored',False))
