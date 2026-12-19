"""Routing-shard ownership differs from every-rank writes."""
import unittest
from copy import deepcopy

from tools.service_validation.installed_receipts import route_cycle, route_observation


class RouteLinks(unittest.TestCase):
    def setUp(self):
        wave=dict(hits=[1,0],calls=[1,0],readers=[2,2],valid_tokens=1,valid_pairs=8,domain_changes=1)
        self.cycle=dict(hits=[2,0],calls=[2,0],readers=[4,4],owned_pairs=[9,7],
                        persistent=True,states_restored=True,all_members_observed=True,
                        named_site_consumed=True,branch='AllGather',semantic_version='v',
                        changed_on_each_rank=False,waves=[wave,deepcopy(wave)],
                        domain_changes=2,unit='probability',domain_sha256='joined')
        self.binding=dict(consumer='unpermute',gain=1,semantic_version='v',
                          routing_reader=dict(consumer='unpermute',levels_or_capacity_factor=1))
        self.member=dict(change_unit='probability',pending_join=False,rejected=0,open_step=False,
                         first_failure=None,recovery_required=False,domain_sha256='joined',
                         domain_changes=[1,1],readers=4,active_pairs=7,changed_steps=[])

    def test_idle_owner_keeps_reader_and_has_no_change(self):
        route_cycle(self.cycle)
        self.assertEqual(route_observation(self.binding,self.member,self.cycle,1),'unpermute')

    def test_wrong_ownership_and_unfinished_receipt(self):
        for k,v in (('pending_join',True),('changed_steps',[1]),('recovery_required',True),
                    ('domain_sha256','different'),('readers',0),('active_pairs',9)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                route_observation(self.binding,dict(self.member,**{k:v}),self.cycle,1)

    def test_member_drift_or_wrong_branch(self):
        for k,v in (('owned_pairs',[16]),('all_members_observed',False),('calls',[2,1]),
                    ('states_restored',False),('changed_on_each_rank',True),('branch','MC2'),
                    ('named_site_consumed',False),('readers',[4,0])):
            with self.subTest(k=k), self.assertRaises(ValueError):
                route_cycle(dict(self.cycle,**{k:v}))

    def test_one_wave_cannot_prove_persistence(self):
        c=self.cycle
        c['waves'][1].update(domain_changes=0,hits=[0,0],calls=[0,0])
        c.update(domain_changes=1,hits=[1,0],calls=[1,0])
        with self.assertRaisesRegex(ValueError,'ROUTE_PERSISTENCE'):
            route_cycle(c)
