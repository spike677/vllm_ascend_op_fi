"""Transport, selector and finalize controls on the Qwen4 development topology."""
from copy import deepcopy
from dataclasses import replace
import unittest

import torch

from fault_injection.b3.quant_squeeze import Squeeze, Span, transform
from fault_injection.b3.service_catalogue import ROUTING_NAME, CONTRACTS
from fault_injection.b3.service_dispatch_ops import quantize_scores
from replica_gather import gather_step
from replica_routes import Domain, Origin, routed, overflow_reference, selector_reference


DP = (7, 11)
EP = DP[::-1]
BOOTS = {7:'first', 11:'second'}
TP = tuple((i,) for i in DP)


def transport(counts, *, interleaved=False):
    lengths = tuple(max(1,n) for n in counts)
    h = max(lengths)
    spans = [tuple(Origin(e,'repeated',5,0,p) for p in range(n)) or (None,)
             for e,n in enumerate(counts)]
    packed = tuple(o for rows in spans for o in rows+(None,)*(h-len(rows)))
    domain = Domain('service',23,TP,EP,tuple(o for o in packed if o is not None),'AllGather','q4')
    hidden = torch.zeros(2*h,2048,dtype=torch.bfloat16)
    gate = torch.zeros(2*h,256)
    for i,o in enumerate(packed):
        if o is not None:
            hidden[i,0] = 10*(o.engine+1)+o.position+1
            gate[i,:9] = torch.tensor([3.,2.4,2.3,1.8,1.4,1.3,1.1,.92,.91])
            gate[i,10] = .05*i
    records = []
    for e,rank in enumerate(DP):
        # Ranks are deliberately ordered differently in DP and EP.
        owners = [i%2 if interleaved else i//128 for i in range(256)]
        local = [i for i,owner in enumerate(owners) if EP[owner]==rank]
        idx = [local.index(i) if i in local else -1 for i in range(256)]
        rows = spans[e]
        segment = slice(e*h,e*h+len(rows))
        # All contributions come from engine 1 in the idle-destination control.
        combined = hidden.clone() if e==1 else torch.zeros_like(hidden)
        records.append(dict(rank=rank,engine=e,boot=BOOTS[rank],run=domain.run,step=domain.step,layer=0,
            tp=TP[e],dp=DP,ep=EP,expert_map=idx,sp=False,pcp=1,hash_router=False,remapped=False,
            dispatch=domain.dispatch,dispatch_count=1,local_origins=rows,dummy=counts[e]==0,
            local_gate=gate[segment].clone(),local_hidden=hidden[segment].clone(),
            gathered_origins=packed,max_tokens_across_dp=h,
            prepared_gate=gate.clone(),prepared_hidden=hidden.clone(),
            combined=combined,reduce_scatter_arg=combined.clone(),scatter_done=True,scatter_group=DP,
            scattered=hidden[e*h:(e+1)*h].clone(),finalized=hidden[segment].clone(),
            local_reader=hidden[segment].clone(),reader_origins=rows))
    return domain,records


def select(d, step, choices):
    reports = []
    for rank in EP:
        rows = []
        for i,o in enumerate(step.origins):
            if o is None:
                rows.append(dict(kind='padding', origin=None))
            else:
                ids = choices[i]
                rows.append(dict(kind='valid', origin=o, source_rank=DP[o.engine], prepare_origin=o,
                                 logical=ids, physical=tuple(ids)))
        reports.append(dict(run=d.run,step=d.step,rank=rank,ep=d.ep,dispatch=d.dispatch,
                            rows=rows,ok=True))
    return routed(d,reports,tuple(range(256)),topk=8,shared=0)


def reference(counts):
    d,records = transport(counts)
    step = gather_step(d, BOOTS, 0, records[::-1])
    return dict(actual_lengths=list(step.local_valid),local_tensor_lengths=list(step.local_rows),
                packed=records[0]['prepared_hidden'][:,0].int().tolist(),
                outputs=[r['local_reader'][:,0].int().tolist() for r in records])


class GatherControl(unittest.TestCase):
    def test_prepare_and_finalize(self):
        for counts,valid in [((3,1),(0,1,2,3)),((3,0),(0,1,2)),((0,2),(2,3)),((0,0),())]:
            for interleaved in (True,False):
                d, records = transport(counts,interleaved=interleaved)
                proof = gather_step(d,BOOTS,0,records[::-1])
                self.assertEqual(proof.active,valid)
                self.assertEqual(proof.local_valid,counts)
                self.assertEqual(proof.owners[1],EP[int(interleaved)])
                self.assertEqual(proof.owners[255],EP[1])

    def test_identity_is_independent_of_value(self):
        d, rows = transport((3,0))
        rows[0]['local_gate'][0].zero_()
        for r in rows:
            r['prepared_gate'][0].zero_()
        self.assertIn(0,gather_step(d,BOOTS,0,rows).active)
        rows[0]['local_gate'][0,0] = -0.
        with self.assertRaisesRegex(ValueError,'GATHER_CONTENT'):
            gather_step(d,BOOTS,0,rows)

    def test_idle_owner_and_reverse_destination_order(self):
        d, rows = transport((3,0))
        proof = gather_step(d,BOOTS,0,rows)
        self.assertTrue(rows[1]['dummy'])
        self.assertEqual(proof.owners[0],rows[1]['rank'])
        ids = {i:(0,*range(i*7+1,i*7+8)) for i in proof.active}
        before = select(d,proof,ids)
        dest = [dict(run=d.run,step=d.step,origin=proof.origins[i],column=j,
                     rank=proof.owners[x],expert=x,dispatch=d.dispatch,
                     expert_slot=2-i if j==0 else 0)
                for i in proof.active for j,x in enumerate(ids[i])]
        weights = torch.full((3,8),.125)
        result,info = overflow_reference(d,before,proof.owners,dest,weights)
        self.assertEqual([info[k] for k in ('expert','capacity','valid_pairs','changed')],[0,1,24,2])
        self.assertEqual(torch.nonzero(weights!=result).tolist(),[[0,0],[1,0]])
        self.assertTrue(torch.equal(result[:,1:],weights[:,1:]))
        self.assertFalse(info['actual_consumption'])
        dest[0]['rank']=rows[0]['rank']
        with self.assertRaisesRegex(ValueError,'DESTINATION'):
            overflow_reference(d,before,proof.owners,dest,weights)

    def test_padding_does_not_participate_in_selection(self):
        for counts in [(0,2),(3,1)]:
            d, rows = transport(counts)
            proof = gather_step(d,BOOTS,0,rows)
            gate = proof.gate
            spans = [Span(str(i),i,i+1) for i in proof.active]
            rounded, info = quantize_scores(gate,spans,CONTRACTS[ROUTING_NAME])
            valid = list(proof.active)
            self.assertEqual(info['valid_rows'],sum(counts))
            for i in set(range(len(gate)))-set(valid):
                self.assertTrue(torch.equal(rounded[i],gate[i]))
            def chosen(x):
                # CPU selector for a reference only. The installed primitive
                # and the independent reader comparison are exercised below.
                return select(d,proof,{i:tuple(torch.topk(x[i],8).indices.tolist()) for i in valid})
            before, after = chosen(gate), chosen(rounded)
            summary = selector_reference(d,before,after,gate[valid],rows[1]['prepared_gate'][valid],
                                         rounded[valid],d.origins,hash_router=False)
            self.assertEqual(summary['changed_score_rows'],sum(counts))
            self.assertEqual(summary['changed_sets'],sum(set(a)!=set(b) for a,b in
                             zip(before.plan.logical,after.plan.logical)))
            self.assertFalse(summary['consumer_proven'])

    def test_scale_sharing_is_local_at_projection(self):
        _, rows = transport((1,1))
        for r in rows:
            x = r['local_hidden']
            q, scale = torch.zeros_like(x,dtype=torch.int8),torch.ones(1)
            a,b,why = transform(x,q,scale,[Span('s',0,1)],Squeeze('shared_int8'))
            self.assertIs(a,q)
            self.assertIs(b,scale)
            self.assertEqual(why,'NOT_CO_SCHEDULED')

    def test_provenance_and_unpaired_results(self):
        d, rows = transport((3,1))
        for key,value in [('run','other'),('step',22),('boot','other'),('engine',0),
                          ('ep',DP),('dp',EP),('sp',True),('dispatch_count',2),('pcp',2),
                          ('dispatch','MC2'),('remapped',True),('hash_router',True),
                          ('dummy',True),('reader_origins',(None,)),('scatter_done',False),
                          ('scatter_group',EP),('max_tokens_across_dp',4),
                          ('gathered_origins',rows[1]['gathered_origins'][::-1]),
                          ('local_origins',rows[0]['local_origins']),
                          ('expert_map',rows[0]['expert_map']),('expert_map',[-1]*256),
                          ('finalized',rows[1]['prepared_hidden'])]:
            bad=deepcopy(rows)
            bad[1][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                gather_step(d,BOOTS,0,bad)
        for key in ['prepared_gate','prepared_hidden','reduce_scatter_arg',
                    'scattered','finalized','local_reader']:
            bad=deepcopy(rows)
            bad[1][key][0,0]+=1
            with self.subTest(key=key),self.assertRaises(ValueError):
                gather_step(d,BOOTS,0,bad)
        with self.assertRaisesRegex(ValueError,'SCATTER_SOURCE'):
            bad=deepcopy(rows)
            bad[1]['reduce_scatter_arg'][0,0]+=1
            bad[1]['combined'][0,0]+=1
            gather_step(d,BOOTS,0,bad)
        with self.assertRaises(ValueError):
            gather_step(d,BOOTS,0,rows[:1])
        with self.assertRaises(ValueError):
            gather_step(replace(d,dispatch='FusedMC2'),BOOTS,0,rows)
