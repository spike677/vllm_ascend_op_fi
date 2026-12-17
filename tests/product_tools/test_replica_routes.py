"""Independent negative controls for EP domain and TP provenance, not device qualification."""
from copy import deepcopy
from dataclasses import replace
import unittest

import torch

from replica_routes import (Domain, Origin, routed, overflow_reference, selector_reference,
                            tp_routes)


Q=((7,1),(12,3))
V=(tuple(range(0,16,2)), tuple(range(1,16,2)))


def domain(tp, counts, dispatch='AllToAllV'):
    origins=tuple(Origin(i,'shared-label',1,0,pos) for i,n in enumerate(counts) for pos in range(n))
    return Domain('service',8,tp,(tp[1]+tp[0])[::-1],origins,dispatch)


def reports(d, ids, mapping, shared=1, reverse=False):
    n=len(mapping)
    owners={i:d.ep[i%len(d.ep)] for i in range(n)}
    by_rank={r:dict(run=d.run, rank=r, step=d.step, dispatch=d.dispatch,ep=d.ep,
                    rows=[dict(kind='padding',origin=None)],ok=True) for r in d.ep}
    destinations=[]
    counts=[0]*n
    for i,o in enumerate(d.origins):
        for rank in d.tp[o.engine]:
            # Duplicate TP selector observations. Shared entries are not routed pairs.
            row=dict(kind='valid',origin=o,prepare_origin=o,source_rank=rank,logical=ids[i],
                     physical=tuple(mapping[e] for e in ids[i])+tuple(range(n,n+shared)))
            by_rank[rank]['rows'].append(row)
    for i in (reversed(range(len(ids))) if reverse else range(len(ids))):
        o=d.origins[i]
        for col,expert in enumerate(ids[i]):
            physical=mapping[expert]
            destinations.append(dict(origin=o,column=col,rank=owners[physical],expert=physical,
                                step=d.step,run=d.run,dispatch=d.dispatch,expert_slot=counts[physical]))
            counts[physical]+=1
    for r in by_rank.values():
        if len(r['rows'])==1:
            r['rows'].append(dict(kind='dummy',origin=None))
    return list(by_rank.values()),owners,destinations[::-1]


def capacity_case(dispatch, reverse):
    d=domain(Q,[5,5],dispatch)
    ids=[(0,)]*3+[(2,)]*2+[(1,)]*3+[(2,)]*2
    mapping=(1,3,0,2)
    rows,owners,order=reports(d,ids,mapping,reverse=reverse)
    selection=routed(d,rows,mapping,topk=1,shared=1)
    weights=torch.full((10,2),.75)
    weights[:,1]=1
    result,m=overflow_reference(d,selection,owners,order,weights)
    return m,weights,result


def reduction(group, seq, dummy, alternate=False):
    shape=[4,8]
    def event(op,dtype,sz,original):
        return dict(op=op,dtype='torch.'+dtype,shape=sz,original=original,group=list(group))
    events=([event('MAX','float32',[8],False),event('SUM','int8',shape,False)] if alternate else
            [event('SUM','bfloat16',shape,True)])
    return dict(events=events,input_shape=shape,alias=not alternate,site='projection',
                sequence=seq,dummy=dummy)


def reductions(tp):
    return [dict(rank=rank,engine=e,ok=True,run='service',
            calls=[reduction(g,5,True)] if e else [reduction(g,10,False),reduction(g,11,False,True)])
            for e,g in enumerate(tp) for rank in g]


class Routes(unittest.TestCase):
    def test_global_expert_and_order(self):
        for branch in ('AllGather','AllToAllV','MC2','FusedMC2'):
            for rev,target in [(False,9),(True,3)]:
                m,weights,out=capacity_case(branch,rev)
                self.assertEqual((m['expert'],m['physical'],m['capacity'],m['assigned']),(2,0,3,4))
                self.assertEqual((m['valid_pairs'],m['changed']),(10,1))
                self.assertEqual((out!=weights).nonzero().tolist(),[[target,0]])
                self.assertEqual(out[target,0],0)
                self.assertEqual(weights[target,0],.75)

    def test_zero_rank_and_holes(self):
        d=domain(V,[8,0],'MC2')
        ids=[(0,)+tuple(range(1+5*i,6+5*i)) for i in range(8)]
        mapping=tuple(range(384))
        rows,owners,order=reports(d,ids,mapping)
        for r in rows:
            r['rows'].insert(2,dict(kind='padding',origin=None))
        selection=routed(d,rows,mapping,topk=6,shared=1)
        out,m=overflow_reference(d,selection,owners,order,torch.ones((8,7)))
        self.assertEqual((m['valid_pairs'],m['capacity'],m['changed']),(48,1,7))
        self.assertEqual(out[:,0].tolist(),[1.0]+[0.0]*7)
        self.assertTrue((out[:,1:]==1).all().item())
        self.assertFalse(m['actual_consumption'])
        with self.assertRaisesRegex(ValueError,'MISSING_EP'):
            routed(d,rows[:-1],mapping,topk=6,shared=1)

    def test_first_missing_link(self):
        d=domain(Q,[1,1])
        mapping=(0,1,2,3)
        rows,owners,dest=reports(d,[(0,1),(2,3)],mapping)
        def select(items):
            return routed(d,items,mapping,topk=2,shared=1)
        valid=select(rows)
        for k,v in [('run','other'),('step',9),('dispatch','AllGather'),('ok',False),('ep',d.ep[::-1])]:
            bad=deepcopy(rows)
            bad[1][k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):select(bad)
        for k,v in [('source_rank',99),('prepare_origin',None),('kind','dummy'),('logical',(1,1))]:
            bad=deepcopy(rows)
            bad[0]['rows'][1][k]=v
            with self.subTest(row=k),self.assertRaises(ValueError):select(bad)
        wrong=deepcopy(rows)
        wrong[0]['rows'][1].update(logical=(3,2),physical=(3,2,4))
        with self.assertRaisesRegex(ValueError,'REPLICA_CONFLICT'):select(wrong)
        for stale in (dest[:-1], dest+dest[:1], [dict(dest[0],rank=98)]+dest[1:],
                      [dict(dest[0],step=1)]+dest[1:]):
            with self.assertRaises(ValueError):
                overflow_reference(d,valid,owners,stale,torch.ones((2,3)))
        with self.assertRaises(ValueError):
            overflow_reference(replace(d,step=12),valid,owners,dest,torch.ones((2,3)))

    def test_selector_origin_and_mapping(self):
        d=domain(Q,[2,1])
        def select(ids, mapping):
            items,_,_=reports(d,ids,mapping)
            return routed(d,items,mapping,topk=2,shared=1)
        before=select([(0,1),(1,2),(2,3)],(0,1,2,3))
        after=select([(0,2),(2,1),(2,3)],(0,1,3,2))
        order=d.origins[::-1]
        scores=torch.tensor([[3.,.6,.5,.1],[.3,3.,2.6,.2],[.2,.1,3.,2.1]])
        prepared=scores.flip(0)
        args=[d,before,after,scores,prepared,prepared.round(),order]
        m=selector_reference(*args,hash_router=False)
        self.assertEqual([m[k] for k in ('changed_sets','order_only','mapping_only')],[1,1,1])
        self.assertFalse(m['consumer_proven'])
        with self.assertRaisesRegex(ValueError,'SELECTOR_ORIGIN'):selector_reference(*args,hash_router=True)
        for pos,bad in [(6,d.origins),(4,scores),(5,prepared),(3,torch.zeros((3,5120))),
                        (1,replace(before,domain=replace(d,step=9)))]:
            modified=list(args)
            modified[pos]=bad
            with self.subTest(pos=pos),self.assertRaises(ValueError):selector_reference(*modified,hash_router=False)

    def test_each_tp_group(self):
        for tp in (Q,V):
            rows=reductions(tp)
            result=tp_routes('service',tp,rows[::-1])
            a,b=result['groups']
            self.assertEqual([a['business_bf16_arguments'],b['business_bf16_arguments']],[1,0])
            self.assertEqual(a['calls'][1]['route'],'FRAMEWORK_CHANNEL_MAX_INT8_SUM')
            self.assertFalse(result['native_proven'])
            for row in rows:
                if row['engine']==1:
                    row['calls'][0]['events'][0]['op']='REDUCE_SCATTER'
            self.assertEqual(tp_routes('service',tp,rows)['groups'][1]['calls'][0]['route'],'REDUCE_SCATTER')
            rows[-1]['calls'][0]['events'][0]['op']='SUM'
            with self.assertRaisesRegex(ValueError,'TP_DISAGREEMENT'):tp_routes('service',tp,rows)
            rows[-1]['calls'][0]['events'][0]['group']=list(tp[0]+tp[1])
            with self.assertRaisesRegex(ValueError,'GROUP'):tp_routes('service',tp,rows)
            with self.assertRaisesRegex(ValueError,'TP_RECEIPTS'):tp_routes('service',tp,rows[:-1])
