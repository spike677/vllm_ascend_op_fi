import unittest
from dataclasses import replace
from hashlib import sha256

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_dispatch_ops import checked_dispatch
from fault_injection.b3.service_expert_ownership import Placement, join_gather, local_experts


def config(members,per_rank,extra=0):
    n=per_rank*len(members)
    slots={r:list(range(i*per_rank,(i+1)*per_rank)) for i,r in enumerate(members)}
    rows=[]
    for r in members:
        mapping=[-1]*n
        for s,p in enumerate(slots[r]):
            mapping[p]=s
        rows.append(dict(rank=r,epoch='load-one',slots=per_rank,mapping=mapping,ep=members))
    return dict(members=members,placements=slots,observations=rows,
                physical_to_logical=tuple(range(n-extra))+tuple(range(extra)),experts=n-extra,epoch='load-one')


def payloads(group):
    d=lambda k:sha256(str(k).encode()).hexdigest()
    return [dict(rank=r,placement=group.identity,digests=[
              d(group.physical_to_logical[p]) for p in slots])
            for r,slots in zip(group.members,group.slots,strict=True)]


class Topology(unittest.TestCase):
    def test_readback_large_unequal_experts_and_explicit_copies(self):
        for width,local in ((4,64),(16,24)):
            members=list(range(3,3*width+1,3))[::-1]
            data=config(members,local)
            group=Placement.verify(**data)
            self.assertEqual(group.replicas(),{})
            self.assertEqual(len(group.verify_copies(payloads(group))),64)
            group=Placement.verify(**config(members,local,2))
            self.assertEqual(set(group.replicas()),{0,1})
            docs=payloads(group)
            group.verify_copies(docs)
            docs[-1]['digests'][-1]='f'*64
            with self.assertRaisesRegex(ValueError,'COPY_DRIFT'):
                group.verify_copies(docs)
            with self.assertRaisesRegex(ValueError,'COPY_MISSING'):
                group.verify_copies(docs[:-1])
            with self.assertRaisesRegex(ValueError,'COPY_ORDER'):
                group.verify_copies(docs[::-1])

    def test_partial_bad_slot_and_epoch(self):
        for key in ('lost','reordered','moved','remapped','epoch','bool','rank'):
            c=config((12,1,7,5),2)
            rows=c['observations']
            if key=='lost':
                rows.pop()
            elif key=='reordered':
                rows[1]['ep']=c['members'][::-1]
            elif key=='moved':
                rows[0]['mapping'],rows[1]['mapping']=rows[1]['mapping'],rows[0]['mapping']
            elif key=='remapped':
                rows[0]['mapping'][:2]=[1,0]
            elif key=='epoch':
                rows[-1]['epoch']='previous'
            elif key=='rank':
                rows[-1]['rank']=rows[0]['rank']
            else:
                rows[1]['rank']=True
            with self.assertRaises(ValueError):
                Placement.verify(**c)
        for missing in ([0,-1],[1,1],[0,2],[0,False],[-2,0]):
            with self.assertRaises(ValueError):
                local_experts(missing,2,2)

    def test_eplb_requires_new_pin_and_complete_placement(self):
        c=config((10,13),2)
        first=Placement.verify(**c)
        c['placements'][10]=[1,0]
        c['observations'][0]['mapping'][:2]=[1,0]
        moved=Placement.verify(**c)
        with self.assertRaisesRegex(ValueError,'COPY_ORDER'):
            moved.verify_copies(payloads(first))
        c['placements'][10]=[2,3]
        c['observations'][0]['mapping']=[-1,-1,0,1]
        with self.assertRaisesRegex(ValueError,'COVERAGE'):
            Placement.verify(**c)


class Gather(unittest.TestCase):
    def setUp(self):
        self.physical=Placement.verify(**config((7,3),2))
        self.domain=dict(engines={7:0,3:1},origins=((0,2),None,(0,4),None))
        ids=torch.tensor([[0,2],[2,3],[1,2],[0,1]])
        shared=torch.full((4,1),4)
        spans=[Span('a',0,1),Span('b',2,3)]
        self.plans=[]
        for rank,start,counts,offsets in (
            (7,0,[2,2],[-1,0,0, 0,0,0, 3,0,0, 0,2,0]),
            (3,2,[3,1],[0,2,0, 0,3,0, 0,-1,0, 0,0,0])):
            plan=checked_dispatch(ids,torch.cat((ids,shared),dim=1),torch.tensor(offsets),
                torch.tensor(counts),spans,experts=4,local_start=start,shared=1)
            self.plans.append((rank,plan))

    def test_nonlocal_idle_owner_and_padding(self):
        out=join_gather(self.physical,self.plans,**self.domain)
        self.assertEqual((out['total'],out['remote_to_idle'],out['across_engines']),(4,2,2))
        self.assertEqual(out['counts'],[[0,3,2],[0,7,2]])
        changed=dict(self.domain,origins=((0,2),None,(1,4),None))
        split=join_gather(self.physical,self.plans,**changed)
        self.assertNotEqual(split['order_sha256'],out['order_sha256'])
        self.assertEqual(split['remote_to_idle'],0)
        self.assertEqual(split['across_engines'],2)

    def test_source_or_destination_cannot_be_guessed(self):
        for rows in (((0,0),(1,1),None,None),((0,0),None,(0,0),None),
                     ((0,0),None,(1,True),None),(None,)*4):
            with self.assertRaises(ValueError):
                join_gather(self.physical,self.plans,**dict(self.domain,origins=rows))
        head,tail=self.plans
        for plans in ([head],[tail,head],[head,head], [head,(3,replace(tail[1],local_order=()))]):
            with self.assertRaises(ValueError):
                join_gather(self.physical,plans,**self.domain)

    def test_identical_count_different_permutation(self):
        first=join_gather(self.physical,self.plans,**self.domain)
        r,p=self.plans[1]
        order=list(p.local_order)
        order[1],order[2]=order[2],order[1]
        self.plans[1]=r,replace(p,local_order=tuple(order))
        second=join_gather(self.physical,self.plans,**self.domain)
        self.assertEqual(first['counts'],second['counts'])
        self.assertNotEqual(first['order_sha256'],second['order_sha256'])
