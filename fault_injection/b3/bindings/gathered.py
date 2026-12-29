"""Ordered DP AllGather. Bind the selector's real concatenated score rows.

One rank may execute only a dummy step. Join all runner ranges before
changing scores or capacity weights, excluding dummy and padded rows.
"""
from collections import Counter
import threading

import torch

from ..quant import same
from .guards import consensus, reject
from ..quant_squeeze import Span, validate_spans
from ..quant_squeeze_join import local_spans
from ..quant_squeeze_v2 import require, _hash
from ..service_admission import permit
from ..service_catalogue import CONTRACTS, ROUTING, OVERFLOW
from ..service_moe_call import Forward


def verify_layout(identity, role, comm):
    from .linear import method, calls
    rep = identity['replica']
    rank = identity['rank']
    from ..service_catalogue import ORDER
    tp, dp, world = rep['tp'], rep['dp'], rep['world']
    require(role in (ROUTING, OVERFLOW, ORDER) and identity['tp'] == tp and rank in tp
            and len(set(world)) == len(world) == len(dp)*len(tp)
            and len(set(dp)) == len(dp) and set(dp) <= set(world)
            and set(tp).intersection(dp) == {rank} and dp[rep['engine']] == rank
            and (identity['ep'] == rep['ep'] and
                 (rep['ep'] is None or set(rep['ep']) == set(world))), 'MOE_DP_GROUP')
    method(comm,'prepare',('hidden_states','router_logits','replace_allreduce'))
    pf = comm.prepare_finalize
    cfg = pf.moe_config
    calls_prepare = calls(method(pf,'_prepare_with_dp_group',('router_logits',)))
    require(cfg.dp_size == len(dp) and cfg.pcp_size == 1
            and list(cfg.dp_group.ranks) == dp and cfg.dp_group.rank_in_group == rep['engine']
            and 'self._prepare_with_dp_group' in calls(method(pf,'prepare',('router_logits',)))
            and sum(calls_prepare.count(k) for k in
                    ('self.moe_config.dp_group.all_gather','group.all_gather')) == 2
            and 'get_dp_group().reduce_scatter' in calls(method(
                pf,'_finalize_with_dp_group',('hidden_states',))), 'MOE_DP_COLLECTIVES')


def joined(scores, evidence):
    """AllGather copies, never sums. Hash the exact producer slice, including dummy.

    This is an owner-to-destination check, not a floating-point comparison
    between independently computed scores. Each TP/DP source has its own hash.
    """
    require(scores.ndim == 2 and len(evidence) > 0 and len(scores) % len(evidence) == 0, 'MOE_DP_SHAPE')
    stride = len(scores)//len(evidence)
    spans = []
    for rank, record in enumerate(evidence):
        require(record and record[0] == rank, 'MOE_DP_ORDER')
        _, n, ranges, fingerprint, dummy = record
        require(dummy is (not ranges), 'MOE_DP_ACTIVITY')
        start = rank*stride
        require(0 < n <= stride and fingerprint == _hash(scores[start:start+n]), 'MOE_DP_SCORE')
        if ranges:
            validate_spans(ranges,n)
            # MRv1 can pad before the local gate as well as in prepare().
            # v1_schedule already proved the exact prefix against query_start_loc,
            # req_indices and every scheduled token count. Never route the suffix.
            require(sum(r.stop-r.start for r in ranges) == ranges[-1].stop, 'MOE_DP_PREFIX')
            spans.extend(Span(str(rank)+'/'+r.sequence,start+r.start,start+r.stop) for r in ranges)
    if spans:
        validate_spans(spans,len(scores))
    return tuple(spans)


class GatheredForward(Forward):
    def __init__(self, live):
        super().__init__(live)
        self.dummy = None
        self.owner = None
        self.counts = Counter()

    def install(self):
        super().install()
        x = self.live
        if hasattr(x.runner,'_dummy_run'):
            x._bind(x.runner,'_dummy_run',self.idle)
        if 'all_gather' in x.branches:
            x._bind(x.branches['all_gather'][0],'prepare',self.gather)

    def fail(self,exc):
        reject(self.live,exc,'moe_dp')
        self.live.pending=None

    def idle(self,base,*args,**kw):
        if self.dummy is not None:
            self.fail(ValueError('MOE_DP_NESTED'))
            return base(*args,**kw)
        self.dummy = threading.get_ident()
        try:
            return base(*args,**kw)
        finally:
            self.dummy = None

    def in_step(self):
        return self.dummy == threading.get_ident() or super().in_step()

    def forward(self,base,*args,**kw):
        if self.owner is not None:
            self.fail(ValueError('MOE_DP_OVERLAP'))
            return base(*args,**kw)
        self.owner = threading.get_ident()
        try:
            return super().forward(base,*args,**kw)
        finally:
            self.owner = None

    def gather(self,base,*args,**kw):
        out = base(*args,**kw)
        if self.owner != threading.get_ident():
            return out
        # Exchange only step metadata and a digest. The native tensor collective
        # determines the order. A local refusal participates with an invalid record.
        x = self.live
        pf = x.comm.prepare_finalize
        group = pf.moe_config.dp_group
        if getattr(pf, 'flat_ep', False):
            from vllm.distributed.parallel_state import get_ep_group
            group = get_ep_group()
        step = self.current()
        rows = local = None
        def source():
            nonlocal local,rows
            local = kw['router_logits']
            require(not args and step is not None and same(local,step['score'])
                    and step.get('expert') is x.expert and kw['replace_allreduce'] is False
                    and 'local_rows' not in step,'MOE_DP_SOURCE')
            dummy = self.dummy is not None or x.frame is None
            rows = () if dummy else local_spans(*x.frame,len(local))
            return (group.rank_in_group,len(local),rows,_hash(local),dummy)
        try:
            evidence = consensus(group,source,'MOE_DP_SOURCE',equal=False)
            spans = consensus(group,lambda: joined(out.router_logits,evidence),'MOE_DP_SPANS')[0]
            if spans:
                step.update(local_rows=len(local),local_valid=rows[-1].stop if rows else 0,
                            score=out.router_logits,source_spans=spans)
            else:
                # Both runners are in _dummy_run while DP waits for its next
                # global idle vote. No valid input, selector change or read.
                self.counts['both_idle'] += 1
                x.pending = None
        except Exception as exc:
            self.fail(exc)
        return out

    def frame(self,n):
        step = self.current()
        if step['branch'] != 'all_gather':
            return super().frame(n)
        require('source_spans' in step and n == len(step['score'])
                and step['branch'] == 'all_gather', 'MOE_DP_FRAME')
        return self.frame_info(step['source_spans'])

    def record_read(self,info,n,output,metrics,source):
        step = self.current()
        if step['branch'] != 'all_gather':
            return super().record_read(info,n,output,metrics,source)
        global_rows = step['rows']
        require(len(output)==step['local_rows'] and not info[-1], 'MOE_DP_RESULT')
        super().record_read(info,global_rows,output,metrics,source)
        local = step['local_valid']
        self.counts.update(steps=1,local=local,peer=info[1]-local,valid=info[1],
                           padding=global_rows-info[1],dummy=int(self.dummy is not None),
                           local_padding=len(output)-local if local else 0)

    def summary(self):
        return dict(self.counts)
