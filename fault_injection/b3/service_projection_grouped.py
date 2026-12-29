"""Join the real grouped-matmul inputs to their dispatched token rows.

The inverse map is local to exactly one AllGather call. Never infer row
ownership from shape, expert histogram or the order of request arrival.
No permission, engine hooks or persistent tensor changes in this module.
"""
from dataclasses import dataclass

import torch

from .primitives import transfer_scale
from .quant import same
from .service_dispatch_ops import checked_dispatch
from .service_projection_plan import UNITS
from .service_expert_packets import previous_call
from .service_projection_events import require, storage


@dataclass(frozen=True)
class RoutedRows:
    counts: torch.Tensor
    reference: torch.Tensor
    indices: tuple
    owners: tuple
    source_rows: int
    total: int

    @classmethod
    def from_dispatch(cls, logical, physical, expanded, counts, spans, *, experts,
                      local_start, shared=0, log2phy=None, allocation=None):
        plan = checked_dispatch(logical, physical, expanded, counts, spans,
                                experts=experts, local_start=local_start,
                                shared=shared, log2phy=log2phy)
        # An EP AllGather dispatcher can keep the physical all-route
        # allocation while the local expert counts own only its prefix.
        # Padding and remote owners must never become update destinations.
        total = len(plan.local_order)
        if allocation is not None:
            require(type(allocation) is int and allocation == physical.numel()
                    and total <= allocation, 'GROUP_ALLOCATION')
            total = allocation
        valid = set(plan.valid)
        slots, owners = [], []
        for slot, (row, choice) in enumerate(plan.local_order):
            if row in valid and choice < len(plan.logical[row]):
                slots.append(slot)
                owners.append((row, choice, plan.logical[row][choice]))
        return cls(counts, counts.clone(), tuple(slots), tuple(owners),
                   len(valid), total)

    def check(self, counts):
        require(same(counts, self.counts) and torch.equal(counts, self.reference),
                'GROUP_COUNTS_CHANGED')


def _one(items):
    require(isinstance(items, (list, tuple)) and len(items) == 1, 'GROUP_LIST')
    return items[0]


def _same_words(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


class ScaleRead:
    """Verify the actual consumer at the first or second grouped projection.

    Producer changes must already be present at entry. Only a scale
    transfer or a borrowed buffer may change operands at this boundary.
    """
    def __init__(self, rows, spec, module, role, packet, stream, *, batch=None, emission=None, opaque=False, terminal=False, observe_only=False):
        unit = UNITS.get(spec.mode)
        require(type(observe_only) is bool and role in ('w13','w2') and
                ((unit in ('persistent_scale','persistent_weight') or
                  spec.mode in ('expert_overflow','router_round')) if observe_only else
                 unit in ('producer','consumer_scale','borrowed_input','persistent_scale')), 'GROUP_MODE')
        self.observe_only=observe_only
        require((unit == 'producer') == (emission is not None or opaque)
                and (not opaque or (role == 'w2' and emission is None))
                and (spec.mode != 'previous' or batch is not None), 'GROUP_ORIGIN')
        require(not terminal or role=='w2','GROUP_TERMINAL')
        self.batch, self.emission, self.opaque = batch, emission, opaque
        self.terminal = terminal
        self.rows, self.spec, self.role, self.stream = rows, spec, role, stream
        self.weight = getattr(module, role+'_weight')
        self.scale = getattr(module, role+'_weight_scale')
        self.bias = getattr(module, role+'_scale_bias')
        q, s = packet
        require(q.ndim == 2 and q.dtype == torch.int8 and s.dtype == torch.float32
                and len(q) == rows.total and s.shape in ((len(q),), (len(q), 1))
                and q.is_contiguous() and s.is_contiguous() and not s.requires_grad,
                'GROUP_PACKET')
        parts = (q, s, self.weight, self.scale, self.bias, rows.counts)
        require(all(t.device == q.device for t in parts) and
                len({storage(t) for t in parts}) == len(parts), 'GROUP_STORAGE')
        require(self.weight.dtype == torch.int32 and self.weight.ndim == 3 and
                self.weight.shape[:2] == (len(rows.counts), q.shape[1]) and
                self.scale.dtype == torch.int64 and self.bias.dtype == torch.float32,
                'GROUP_W4')
        self.q, self.s = q, s
        self.started = self.completed = self.unverified = False

    def arguments(self,kwargs,fused):
        a = kwargs
        self.rows.check(a['group_list'])
        require(a['group_list_type'] == 1 and same(_one(a['weight']), self.weight),
                'GROUP_WEIGHT')
        key = 'x_scale' if fused else 'per_token_scale'
        if fused:
            require(self.role == 'w13' and a['dequant_mode'] == 0
                    and same(_one(a['weight_assist_matrix']), self.bias)
                    and same(_one(a['weight_scale']), self.scale), 'GROUP_FUSION')
            q, s = a['x'], a[key]
        else:
            expected = self.scale.unsqueeze(-2) if self.role == 'w13' else self.scale
            require(a['split_item'] == 2 and a['group_type'] == 0
                    and a['output_dtype'] == torch.bfloat16 and same(_one(a['bias']), self.bias)
                    and same(_one(a['scale']), expected), 'GROUP_FORMAT')
            q, s = _one(a['x']), _one(a[key])
        require(same(q, self.q) and same(s, self.s), 'GROUP_PRODUCER_DRIFT')
        return key,q,s

    def invoke(self, op, args, kwargs, *, fused, current_stream):
        require(not self.observe_only and not self.started and not args and current_stream() == self.stream,
                'GROUP_CALL')
        self.started = True
        key,q,s=self.arguments(kwargs,fused)
        a=kwargs
        initial_q, initial_s = q.clone(), s.clone()
        rows = self.rows.indices
        passed = s
        details = {}
        if self.spec.mode == 'weight_scale':
            # Every gate and up channel was changed once, under the drain.
            # Count only live assignments read at W13. W2 is an unchanged consumer.
            changed = len(rows) if self.role=='w13' else 0
        elif self.opaque:
            changed = 0
            details['reason'] = 'FUSED_SOURCE_UNEXPOSED'
        elif self.emission is not None:
            details = self.emission.accept(q, s)
            changed = details['changed']
        elif self.spec.mode == 'previous':
            changed = 0
            details['eligible'] = len(self.batch.previous)
        elif rows:
            index = torch.tensor(rows, device=s.device, dtype=torch.int64)
            original = s.index_select(0, index)
            require(torch.isfinite(original).all().item() and (original >= 0).all().item(),
                    'GROUP_SCALE_VALUE')
            new = transfer_scale(original, gain=self.spec.gain)
            require(torch.equal(new > 0, original > 0), 'GROUP_UNDERFLOW')
            passed = s.clone()
            passed.index_copy_(0, index, new)
            # Compare the entire argument, including any non-finite padding, by bits.
            ref = initial_s.clone()
            ref.index_copy_(0, index, original * self.spec.gain)
            require(storage(passed) != storage(s) and _same_words(passed, ref), 'GROUP_SCALE')
            changed = int((new != original).sum().item())
        else:
            changed = 0
        actual = dict(a)
        if self.spec.mode == 'transfer':
            actual[key] = passed if fused else [passed]
        # qprod77r: this W4A8 down projection consumes its code storage
        # destructively. Compare the actual private operand *before* the
        # single call, then recheck the producer and the passed scale.
        # Borrowing the real input address is a distinct operation.
        code = None
        def private_call():
            nonlocal code
            require(code is None and current_stream()==self.stream,'GROUP_PRIVATE_CALL')
            code = q.clone()
            require(code.is_contiguous() and code.stride()==q.stride()
                    and type(code) is type(q) and code.dtype==q.dtype
                    and storage(code) not in {storage(x) for x in (q, initial_q, s, passed)}
                    and torch.equal(code,initial_q) and torch.equal(q,initial_q),
                    'GROUP_PRIVATE_CODES')
            actual['x']=[code]
            details['private_code_bytes']=code.numel()
            return op(**actual)

        # Leave this bit set if the operator or any postcondition raises,
        # including an asynchronous device error in a comparison itself.
        self.unverified = True
        try:
            if self.spec.mode == 'previous':
                result, changed = previous_call(lambda: op(**actual), self.batch, q, initial_q,
                                                stream=self.stream, current_stream=current_stream,
                                                terminal_skip=private_call if self.terminal else None)
                details['restored'] = changed
                if self.terminal and changed:
                    require(code is None and same(_one(actual['x']),q),'GROUP_BORROW_ADDRESS')
                    details['restored_packet_bytes']=q.numel()
            elif self.terminal:
                # On this fused path the secondary activation producer is
                # opaque. An identical copy protects its result during use.
                require(self.spec.mode in ('transfer','weight_scale') or self.opaque,'GROUP_TERMINAL_MODE')
                result = private_call()
            else:
                result = op(**actual)
        finally:
            require(current_stream() == self.stream, 'GROUP_STREAM_CHANGED')
            require(torch.equal(initial_q, q), 'GROUP_CODES_CHANGED')
            require(_same_words(initial_s, s), 'GROUP_SCALE_CHANGED')
            self.rows.check(a['group_list'])
        if rows and self.spec.mode == 'transfer':
            require(_same_words(passed, ref), 'GROUP_OPERAND_CHANGED')
        if code is not None:
            output=_one(result)
            require(storage(output) not in {storage(t) for t in (q,code,s,passed)},
                    'GROUP_OUTPUT_ALIAS')
            details['private_code_changed']=not torch.equal(code,initial_q)
        self.unverified = False
        self.completed = True
        return result, dict(details, valid=len(rows), skipped=self.rows.total-len(rows), changed=changed,
                            role=self.role, fused=fused, consumer_reads=1, source_intact=True)
