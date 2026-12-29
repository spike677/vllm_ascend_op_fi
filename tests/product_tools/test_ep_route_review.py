"""Independent receipt checks reuse the real tensor and inverse-permutation fixtures."""
from copy import deepcopy
import json
import unittest

from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
from fault_injection.b3.service_expert_ownership import Placement
from tools.service_validation import ep_route_review as review
from tools.service_validation.q4_schedule_review import sources
from test_gather_route import OP,local,execute
from test_ep_route_session import Replay


def sample(name, *, detail=True):
    owners,_,rows=sources(((),(1,4)))
    layout=Placement.contiguous(epoch=OP,members=owners.ep,experts=256)
    members=[Replay(local(owners,i,rows,name),layout) for i in range(4)]
    for member in members:
        member.s.streams[0].detail=detail
    parts=[execute(x) for x in members]
    for i,x in enumerate(members):
        e,j=divmod(i,2)
        x.reduce((parts[j]+parts[j+2]).chunk(2)[e].clone())
    raw=[]
    for i,x in enumerate(members):
        j=i-i%2
        raw.append(x.finish(members[j].partial+members[j+1].partial))
    args=dict(owners=owners,layout=layout,k=8,epoch=OP,name=name)
    pending=json.loads(json.dumps(raw,allow_nan=False))
    received=review._replay(pending,**args,pending=True)
    before=[dict(rank=r,boot=b,report=v) for r,b,v in zip(owners.members,owners.boots,received,strict=True)]
    return args,before,json.loads(json.dumps(received,allow_nan=False))


class Receipts(unittest.TestCase):
    def test_query_without_detail_is_not_an_empty_route(self):
        with self.assertRaisesRegex(ValueError,'EP_DETAIL_MISSING.*DCAT_EP_DETAIL=acceptance'):
            sample(OVERFLOW_NAME,detail=False)

    def test_complete_vs_capped_named_routes(self):
        from tools.service_validation.visual_cases import route_detail
        full=dict(stream=[],records=list(range(36)),completed_steps=36,
                  retained_steps=36,replayed_steps=36,sample_complete=True)
        route_detail([full,full])
        limited=dict(full,records=full['records'][:13],sample_complete=False,retained_steps=13,
                     replayed_steps=13,detail_limit='EP_LAYER_BUDGET')
        with self.assertRaisesRegex(ValueError,'EP_ROUTE_DETAIL 13/36 EP_LAYER_BUDGET'):
            route_detail([full,limited])
        with self.assertRaisesRegex(ValueError,'EP_ROUTE_DETAIL'):
            route_detail([dict(full,replayed_steps=13),full])

    def test_names_and_topology(self):
        archived,descriptions=review.descriptions()
        self.assertEqual({c['row'] for c in archived},{7,13})
        for c in descriptions:
            args,before,values=sample(c['name'])
            self.assertEqual(review.last_read(values,before,values,**args),0)
            counts=review._traffic(values,args['owners'],args['layout'],8)
            self.assertEqual([sum(x) for x in zip(*counts.values())],[40,20,20])
            self.assertFalse(any(r['selection_change_proven'] for r in values))

    def test_physical_readers_and_permit_are_not_interchangeable(self):
        args,_,values=sample(OVERFLOW_NAME)
        altered=deepcopy(values)
        altered[-1]['from_peer']+=1
        with self.assertRaisesRegex(ValueError,'EP_ROUTE_DESTINATION'):
            review._traffic(altered,args['owners'],args['layout'],8)
        from tools.service_validation.qsa_producer_review import contracts_match
        group=args['owners'].members
        initial=[dict(sites={OVERFLOW_NAME:dict(ticket=str(r),dispatch={},witness=str(r),
                      ownership={'member':r})}) for r in group]
        rows=[r['sites'][OVERFLOW_NAME] for r in initial]
        self.assertTrue(contracts_match(rows,initial,OVERFLOW_NAME,members=group))
        self.assertFalse(contracts_match(rows[:-1],initial[:-1],OVERFLOW_NAME,members=group))
        self.assertFalse(contracts_match(rows[::-1],initial,OVERFLOW_NAME,members=group))

    def test_aggregated_prepare_must_be_complete_and_reproducible(self):
        args,before,values=sample(OVERFLOW_NAME)
        for k,v in (('pending_join',True),('from_peer',-1),('readers',0),
                    ('domain_sha256','0'*64)):
            part=deepcopy(before)
            part[1]['report'][k]=v
            with self.subTest(k=k),self.assertRaisesRegex(ValueError,'EP_ROUTE_(STATUS|REPLAY)'):
                review.last_read(values,part,values,**args)

    def test_incomplete_or_changed(self):
        args,before,values=sample(OVERFLOW_NAME)
        for k,v in (('steps',0),('active_pairs',999),('remote_to_idle',0),('domain_changes',[5])):
            broken=deepcopy(values)
            broken[0][k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):
                review.last_read(values,before,broken,**args)
        for part in (before[:-1],before[::-1],[before[1],*before[1:]]):
            with self.assertRaises(ValueError):
                review.last_read(values,part,values,**args)

    def test_late_input_cannot_count_as_dummy(self):
        args,_,values=sample(ROUTING_NAME)
        prior=[dict(v,records=[],steps=0,domain_changes=[]) for v in values]
        with self.assertRaisesRegex(ValueError,'EP_ROUTE_LATE_WORK'):
            review._extend(prior,values,draining=True)
        altered=deepcopy(values)
        altered[-1]['records'][0]['ids'][0].reverse()
        with self.assertRaisesRegex(ValueError,'EP_ROUTE_PREFIX'):
            review._extend(values,altered,draining=False)
