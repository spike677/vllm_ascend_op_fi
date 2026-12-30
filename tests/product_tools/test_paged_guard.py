"""Exercise all TP ranks together; an asymmetric early return breaks the barrier."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from threading import Barrier
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3.bindings import paged, paged_agreement as guard
from fault_injection.b3.quant_squeeze_join import SqueezeCounters


class Session(paged.Paged):
    def __init__(self, rank, mode, width):
        self.module = NS(member=rank,tp=tuple(range(4,4+width)))
        self.spec = NS(mode=mode,gain=dict(key_post_int4=16,tail_column=2,
                                         first_key_mass=1,misdirect_kv=1)[mode])
        self.g = dict(num_attention_heads=32,num_key_value_heads=max(1,width//2))
        self.steps = 1
        self.reader = self.first_failure = None
        self.stats = SqueezeCounters()
        self.frame = ({},{'only':1})
        self.page_history = {}
        self.counts = Counter()
        self.details = {}
        self.rejected = self.calls = self.hits = 0
        self.path = 'layer.self_attn'
        # Distinct physical blocks for each member. Equal logical K/V per pair.
        self.block = 1+rank%2
        x = torch.arange(32).reshape(8,1,4).float()/7 + rank//2
        self.k,self.v = [t.bfloat16().repeat(4,1,1,1) for t in (x+1,x+5)]
        self.a = NS(key_cache=self.k,value_cache=self.v,num_kv_heads=1,head_size=4,
                    scale=.5,sliding_window=4)
        self.meta = NS(num_actual_tokens=1,attn_state=NS(name='DecodeOnly'),causal=True,
                       block_tables=torch.tensor([[0,self.block,3]],dtype=torch.int32))
        self.query = torch.ones(1,2,4,dtype=torch.bfloat16)
        self.at(5)

    def at(self,index):
        self.index = index
        self.meta.seq_lens = torch.tensor([index+9])
        self.meta.seq_lens_list = [index+9]
        self.meta.slot_mapping = torch.tensor([8*self.block+index])
        self.source = (self.path,self.k[self.block,index].clone(),self.v[self.block,index].clone())

    def active(self):return True
    def spans(self,n):return [1]
    def record(self,path,changed,**fields):
        self.hits += int(changed)
        self.counts.update(fields)

    def native(self,q,k,v,kv,meta,output):
        self.calls += 1
        if self.reader is not None:
            self.reader['read']='fia'
        if self.spec.mode=='first_key_mass':
            normal,_ = paged.proxy(q[0],self.k[self.block,1:6],self.v[self.block,1:6],.5,1)
            return normal[None].bfloat16()
        return output

    def run(self):
        result=self.published(self.path,self.a,self.native,self.query,*self.source[1:],None,
                              self.meta,torch.zeros_like(self.query))
        if self.reader:
            gate=torch.zeros(1,8)
            self.sigmoid_input(self.path,lambda:(gate,))
            self.gated_read(self.path,lambda x:x,gate.sigmoid()*result.flatten(1))
        return result


def run_all(group):
    n=len(group)
    barrier=Barrier(n,timeout=10)
    queue=[None]*n
    def collect(tp,packet):
        from threading import current_thread
        me=current_thread().rank
        queue[me]=packet.copy()
        barrier.wait()
        answer=list(queue)
        barrier.wait()
        return answer
    def one(a):
        from threading import current_thread
        current_thread().rank=a.module.member
        return a.run()
    with patch.object(guard,'exchange',collect), ThreadPoolExecutor(n) as pool:
        return list(pool.map(one,group))


class PageProtocol(unittest.TestCase):
    def pair(self,mode='key_post_int4',width=2):
        return [Session(i,mode,width) for i in range(width)]

    def check_rejection(self,group,code):
        before=[paged.digest((s.k,s.v)) for s in group]
        run_all(group)
        for s,d in zip(group,before):
            self.assertEqual(s.first_failure['code'],code)
            self.assertEqual((s.calls,s.rejected,s.stats.counts['failed'],s.hits),(1,1,1,0))
            self.assertIsNone(s.reader)
            self.assertEqual(paged.digest((s.k,s.v)),d)
            json.dumps(s.details,allow_nan=False)

    def test_one_bad_slot_does_not_strand_other_three_ranks(self):
        group=self.pair(width=4)
        group[1].meta.slot_mapping[0]+=1
        self.check_rejection(group,'PAGED_SLOT')
        for s in group:
            info=s.first_failure
            self.assertEqual(info['agree']['first_rank'],5)
            self.assertEqual(info['block_tables']['width'],3)
            self.assertEqual(info['k']['strides'],[32,4,4,1])
            self.assertEqual(info['partition']['replicas'],info['replicas'])

    def test_batch_target_independent_of_scheduler_order_and_prefix(self):
        from fault_injection.b3.quant_squeeze import Span
        for mode in ('key_post_int4','tail_column','misdirect_kv'):
            group=self.pair(mode)
            for a in group:
                a.spans=lambda n:[Span('a',0,1),Span('b',1,2)]
                a.frame=({},dict(b=1,a=1))
                a.query=a.query.repeat(2,1,1)
                a.meta.num_actual_tokens=2
                a.meta.block_tables=torch.tensor([[0,a.block,3],[0,3,1]],dtype=torch.int32)
            for idx in range(3,6):
                snapshots=[]
                for a in group:
                    a.at(idx)
                    a.meta.seq_lens_list.append(13)
                    a.meta.slot_mapping=torch.tensor([8*a.block+idx,29])
                    a.source=(a.path,*(torch.stack((t[a.block,idx],t[3,5])) for t in (a.k,a.v)))
                    snapshots.append(paged.digest((a.k,a.v)))
                run_all(group)
                for a,h in zip(group,snapshots):
                    self.assertEqual(paged.digest((a.k,a.v)),h)
            for a in group:
                self.assertEqual(a.rejected,0)
                self.assertGreater(a.hits,0)
                self.assertEqual(a.details[a.path]['max_requests'],2)
                a.meta.block_tables[1,1]=a.block
            before=[a.hits for a in group]
            run_all(group)
            self.assertEqual([a.hits for a in group],before)
            self.assertFalse(any(a.rejected for a in group))

    def test_stale_cpu_length(self):
        group=self.pair()
        meta=group[0].meta
        meta.seq_lens_gpu=meta.seq_lens.clone()
        meta.seq_lens[0]+=1
        meta.seq_lens_cpu=meta.seq_lens
        run_all(group)
        for s in group:
            self.assertEqual((s.hits,s.rejected),(1,0))
        d=group[0].details[group[0].path]
        self.assertEqual((d['source'],d['length'],d['drift_steps']),('seq_lens_list',14,1))

    def test_wrong_consumer_length_still_refused(self):
        group=self.pair()
        group[0].meta.seq_lens_list[0]+=1
        self.check_rejection(group,'PAGED_SLOT')

    def test_bad_block_prevents_all_writes(self):
        group=self.pair()
        group[0].meta.block_tables[0,1]=3
        self.check_rejection(group,'PAGED_BLOCKS')

    def test_asymmetric_decode_eligibility(self):
        group=self.pair()
        group[0].meta.num_actual_tokens=2
        self.check_rejection(group,'PAGED_TP_STEP')

    def test_finite_bf16_drift_four_operations_and_two_replica_groups(self):
        for mode in ('tail_column','key_post_int4','first_key_mass','misdirect_kv'):
            group=self.pair(mode,4)
            for j in (1,3):
                b=group[j]
                for x in (b.k,b.v):
                    x[b.block,5,0,0].view(torch.int16).add_(1 if j==1 else 13)
            before=[paged.digest((s.k,s.v)) for s in group]
            for index in ([3,4,5] if mode=='misdirect_kv' else [5]):
                for s in group:s.at(index)
                run_all(group)
            for s,h in zip(group,before):
                self.assertEqual((s.rejected,s.hits,s.stats.counts['failed']),(0,1,0),s.first_failure)
                d=s.details[s.path]['agreement']
                self.assertEqual(d['before'],d['restored'])
                self.assertEqual(d['last']['prepare']['max_ulp'],13)
                self.assertGreater(d['max_abs'],0)
                self.assertGreater(d['max_rel'],0)
                self.assertEqual(paged.digest((s.k,s.v)),h)

    def test_distinct_jitter_votes_skip_then_reads(self):
        group=self.pair('misdirect_kv',4)
        for j,s in enumerate(group):
            for x in (s.k,s.v):
                x[s.block,4].copy_(x[s.block,3])
                x[s.block,4].view(torch.int16).add_(4+j%2)
        for i in (3,4,5,6):
            for s in group:s.at(i)
            run_all(group)
            for s in group:
                self.assertEqual((s.hits,s.rejected),(int(i==6),0),s.first_failure)

    def test_discrete_identity_and_nonfinite_are_rejected(self):
        group=self.pair('tail_column',4)
        group[-1].frame=({}, {'different':1})
        self.check_rejection(group,'PAGED_TP_STEP')
        group=self.pair()
        for s in group:
            s.v[s.block,5,0,1]=float('nan')
            s.at(5)
        self.check_rejection(group,'PAGED_FINITE')

    def test_local_history_is_exact_even_for_one_ulp(self):
        group=self.pair('misdirect_kv')
        for i in (3,4,5):
            for s in group:s.at(i)
            if i==5:
                group[1].v[2,4,0,0].view(torch.int16).add_(1)
            run_all(group)
        for s in group:
            self.assertEqual((s.hits,s.first_failure['code']),(0,'PAGED_HISTORY'))

    def test_quantization_threshold_still_requires_exact_projection(self):
        a=torch.tensor([1.,.00446],dtype=torch.bfloat16)
        row=guard.row_bytes([a,a])
        projected=guard.row_bytes([((a.float()*112).round().clamp(-7,7)/112).bfloat16(),a])
        self.assertTrue(guard._quantized(row,projected,2))
        self.assertFalse(guard._quantized(row,row,2))

    def test_tp4_cross_zero_is_diagnostic_for_every_mode(self):
        for mode in ('tail_column','key_post_int4','first_key_mass','misdirect_kv'):
            group=self.pair(mode,4)
            for j,s in enumerate(group):
                for x in (s.k,s.v):
                    x[s.block,5,0,0]=.01 if j%2 else -.01
                    x[s.block,5,0,1]=.03125 if j%2 else -.03125
            snapshots=[paged.digest((s.k,s.v)) for s in group]
            for index in ([3,4,5] if mode=='misdirect_kv' else [5]):
                for s in group:s.at(index)
                run_all(group)
            for s,h in zip(group,snapshots):
                self.assertEqual((s.hits,s.rejected,s.stats.counts['failed']),(1,0,0),s.first_failure)
                d=s.details[s.path]['agreement']
                self.assertGreater(d['last']['prepare']['max_ulp'],30213)
                self.assertGreaterEqual(d['last']['prepare']['max_abs'],.05)
                self.assertEqual(d['last']['prepare']['max_rel'],2.)
                self.assertEqual(d['before'],d['restored'])
                self.assertEqual(d['quantization_checked'],mode=='key_post_int4')
                self.assertEqual(h,paged.digest((s.k,s.v)))

    def test_identically_corrupt_int4_write_rejected_on_all_ranks(self):
        group=self.pair(width=4)
        wrong=lambda mode,gain,k,v,b,i:[(k[b,i],k[b,i]+1)]
        with patch.object(paged,'changes',wrong):
            self.check_rejection(group,'PAGED_INT4_WRITE')

    def test_divergent_history_is_telemetry(self):
        group=self.pair('first_key_mass')
        group[0].k[1,1,0,2]+=1
        run_all(group)
        for s in group:
            self.assertEqual((s.hits,s.rejected),(1,0))
            self.assertEqual(s.details[s.path]['agreement']['max_abs'],1)

    def test_restore_before_native_if_another_rank_refuses_write(self):
        group=self.pair('tail_column')
        original=paged.changes
        def fail(mode,gain,k,v,b,i):
            if b==2:raise ValueError('PAGED_TEST')
            return original(mode,gain,k,v,b,i)
        seen=[]
        def record(q,k,v,kv,meta,out):
            seen.append(paged.same(group[0].v[1,5],v))
            group[0].calls+=1
            return out
        group[0].native=record
        with patch.object(paged,'changes',fail):
            self.check_rejection(group,'PAGED_TEST')
        self.assertEqual(seen,[True])

    def test_writes_use_logical_head_and_exact_local_restore(self):
        for mode in ('key_post_int4','tail_column','first_key_mass','misdirect_kv'):
            group=self.pair(mode,4)
            before=[paged.digest((s.k,s.v)) for s in group]
            for index in ([3,4,5] if mode=='misdirect_kv' else [5]):
                for s in group:s.at(index)
                run_all(group)
            for s,d in zip(group,before):
                self.assertEqual((s.rejected,s.hits,s.counts['agreed']),(0,1,1),s.first_failure)
                self.assertEqual(d,paged.digest((s.k,s.v)))
                proof=s.details[s.path]['agreement']
                self.assertEqual(proof['before'],proof['restored'])
                self.assertEqual(proof['read']==proof['before'],mode=='first_key_mass')

    def test_real_native_exception_not_retried(self):
        s=Session(0,'tail_column',1)
        d=paged.digest((s.k,s.v))
        def fail(*a):
            s.calls+=1
            raise RuntimeError('upstream')
        s.native=fail
        with self.assertRaisesRegex(RuntimeError,'upstream'):s.run()
        self.assertEqual(s.calls,1)
        self.assertIsNone(s.reader)
        self.assertEqual(d,paged.digest((s.k,s.v)))

    def test_missing_consumer_once_and_reversible(self):
        group=self.pair()
        def unproven(*a):
            group[0].calls+=1
            return a[-1]
        group[0].native=unproven
        self.check_rejection(group,'PAGED_READER_UNPROVEN')

    def test_bnsd_cache_preserves_storage(self):
        s=Session(0,'key_post_int4',1)
        s.a.key_cache=s.k.transpose(1,2)
        s.a.value_cache=s.v.transpose(1,2)
        s.a.use_bnsd_kv_cache=True
        s.run()
        self.assertEqual((s.calls,s.hits),(1,1),s.first_failure)

    def test_bfloat_distance_nonfinite_negative_and_zero(self):
        def data(x):return guard.row_bytes([torch.tensor(x,dtype=torch.bfloat16)])
        self.assertEqual(guard.distance(data([-1.,-0.]),data([-1.-1/128,0.]))['max_ulp'],1)
        self.assertTrue(guard.distance(data([float('nan')]),data([0]))['nonfinite'])

    def test_only_failed_rollback_is_fatal_on_every_rank(self):
        group=self.pair('tail_column')
        base=paged.temporary
        from contextlib import contextmanager
        @contextmanager
        def damaged(pairs):
            with base(pairs) as changed:
                yield changed
            if pairs[0][0].data_ptr()==group[1].v[2,5].data_ptr():
                raise RuntimeError('PAGED_RESTORE')
        with patch.object(paged,'temporary',damaged):
            with self.assertRaisesRegex(RuntimeError,'PAGED_RESTORE'):
                run_all(group)
        for s in group:
            self.assertEqual(s.first_failure['code'],'PAGED_RESTORE')
            self.assertEqual((s.hits,s.calls),(0,1))

    def test_one_inconsistent_step_does_not_poison_the_next(self):
        group=self.pair()
        group[1].meta.slot_mapping.fill_(-1)
        self.check_rejection(group,'PAGED_SLOT')
        for s in group:
            s.steps+=1
            s.at(6)
        run_all(group)
        for s in group:
            self.assertEqual((s.hits,s.calls,s.rejected),(1,2,1))
            self.assertEqual(s.first_failure['step'],1)

    def test_group_checks_span_multiple_diagnostic_chunks(self):
        a,b=b'\0\0'*70000,b'\0\0'*69999+b'\1\0'
        chunks=[(a[i:i+131072],b[i:i+131072])for i in (0,131072)]
        with patch.object(guard,'exchange',side_effect=[[dict(chunk=i),dict(chunk=j)]for i,j in chunks]):
            self.assertEqual(guard.compare((1,2),[(0,1)],a,len(a))['max_ulp'],1)

class ObserverSafety(unittest.TestCase):
    def binding(self,cls=None):
        from fault_injection.b3.bindings.execution import LinearBinding
        obj=object.__new__(cls or LinearBinding)
        obj._init_schedule(NS(),NS(member=0),None,NS(mode='previous'),False)
        obj.active=lambda: True
        obj.details={}
        obj.reader=obj.source=obj.history=None
        obj.counts=Counter()
        obj.per_path=Counter()
        obj.spans=lambda n:()
        return obj

    def decline(self,x,callback,*args,after=False):
        called=[]
        sentinel=object()
        def native(*a,**kw):
            called.append(1)
            return sentinel
        out=x.dispatch_checked('test',callback,native,lambda:None,args,{})
        self.assertIs(out,sentinel)
        self.assertEqual((len(called),x.rejected,x.stats.counts['failed']),(1,1,1))
        self.assertEqual(x.first_failure['site'],'test')

    def test_decoder_rejects_invalid_gate_before_call(self):
        from functools import partial
        x=self.binding()
        self.decline(x,partial(x.gate,'m'),torch.zeros(1,3))

    def test_decoder_rejects_missing_reader_after_call(self):
        from functools import partial
        x=self.binding()
        self.decline(x,partial(x.row,'m'),torch.zeros(1,2))
        self.assertIsNone(x.reader)

    def test_outputs_missing_local_still_calls_gather(self):
        x=self.binding()
        x.reader={}
        self.decline(x,x.gather,torch.zeros(1,2))

    def test_projection_invalid_packet_declines_once(self):
        x=self.binding()
        x.reader=('p',None,None,())
        self.decline(x,x.product,torch.zeros(1,2))

    def test_pcp_before_and_after_native(self):
        from fault_injection.b3.bindings.pcp import PCP
        import threading
        x=self.binding(PCP)
        self.decline(x,x.restore,torch.zeros(1,2))
        x=self.binding(PCP)
        x.thread=threading.get_ident()
        x.pending={}
        x.group=NS(ranks=[0,1],cpu_group=None)
        def vote(out,value,group):
            out[:]=[value,value]
        with patch.object(torch.distributed,'all_gather_object',vote):
            self.decline(x,x.gather,torch.zeros(1,2))

    def test_owner_copy_drift_declined_on_both_peers(self):
        from fault_injection.b3.bindings.gathered import GatheredForward
        import threading
        x=self.binding()
        x.comm=NS(prepare_finalize=NS(moe_config=NS(dp_group=NS(rank_in_group=0,ranks=[0,1],cpu_group=None))))
        x.expert=object()
        local=torch.ones(2,3)
        x.pending=dict(score=local,expert=x.expert)
        f=object.__new__(GatheredForward)
        f.live=x
        f.owner=f.dummy=threading.get_ident()
        bad=NS(router_logits=torch.zeros(4,3))
        calls=[]
        def vote(out,value,group):
            if not calls:
                out[:]=[value,(None,(1,*value[1][1:]))]
            else:
                out[:]=[value,(None,())]
            calls.append(1)
        with patch.object(torch.distributed,'all_gather_object',vote):
            result=f.gather(lambda **kw:bad,router_logits=local,replace_allreduce=False)
        self.assertIs(result,bad)
        self.assertEqual((len(calls),x.rejected,x.first_failure['code']),(2,1,'MOE_DP_SCORE'))

    def test_native_exceptions_and_unrestored_bytes_propagate(self):
        x=self.binding()
        def error():raise ValueError('native')
        def damaged(base):
            base()
            raise RuntimeError('QMM_INPUT_RESTORATION')
        with self.assertRaisesRegex(ValueError,'native'):
            x.dispatch_checked('apply',lambda base:base(),error,lambda:None,(),{})
        with self.assertRaisesRegex(RuntimeError,'RESTORATION'):
            x.dispatch_checked('apply',damaged,lambda:None,lambda:None,(),{})
        self.assertFalse(x.rejected)

    def test_recomputed_and_softcap_allow_one_rounding_only(self):
        from fault_injection.b3.bindings.outputs import check_softcap
        from fault_injection.b3.bindings.guards import recomputed
        x=torch.tensor([[20.]],dtype=torch.bfloat16)
        y=x.clone()
        y.view(torch.int16).sub_(1)
        inf=torch.full_like(x,torch.inf)
        self.assertTrue(recomputed(x,y))
        self.assertFalse(recomputed(inf,inf))
        self.assertFalse(recomputed(x,x.float()))
        check_softcap(inf,inf,y,[0],1,20.)
        y.view(torch.int16).sub_(1)
        with self.assertRaisesRegex(ValueError,'LOGIT_CAP'):
            check_softcap(inf,inf,y,[0],1,20.)

    def test_qmm_restore_error_survives_fallback_and_attempts_every_row(self):
        from fault_injection.b3.quant_squeeze_join import _restore_rows
        x=self.binding()
        bad=NS()
        def unavailable(t):
            raise RuntimeError('device copy failed')
        bad.copy_=unavailable
        updated=torch.tensor([2],dtype=torch.int8)
        old=torch.tensor([3],dtype=torch.int8)
        def restore(base):
            base()
            _restore_rows([bad,updated],[(0,old),(1,old)])
        with self.assertRaisesRegex(RuntimeError,'QMM_INPUT_RESTORATION') as error:
            x.dispatch_checked('npu_quant_matmul',restore,lambda:None,lambda:None,(),{})
        self.assertEqual(str(error.exception.__cause__),'device copy failed')
        self.assertTrue(torch.equal(updated,old))
        self.assertFalse(x.rejected)
