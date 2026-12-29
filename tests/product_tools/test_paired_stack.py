"""Reconcile real CPU Worker receipts without inventing a field permit."""
import asyncio
from copy import deepcopy
import json
from unittest.mock import patch
import unittest

from dcatpfi_tools.b3_public_names import service_public_names
from dcatpfi_tools.service_replicas import merge_views
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_expert_binding import EP_ALL,EP_SHARED,EP_PREVIOUS,FILTER,EP_FILTER
from fault_injection.b3.service_expert_join import GatherColumns
from fault_injection.b3.service_projection_plan import contract_rows
from tools.service_validation import paired_q4 as paired,paired_routes as transport
from tools.service_validation import ep_layer_review as audit
from tools.service_validation.visual_cases import ep_shared_samples,previous_samples,cases
import test_ep_stack_call as data


class Four(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t=data.Stack('test_transfer')
        cls.addClassCleanup(t.doCleanups)
        t.setUp()
        cls.name=next(n for n in EP_ALL if CONTRACTS[n].mode=='transfer')
        cls.sites=[i.targets[cls.name].facts for i in t.inv]
        raw,c=t.cycle(cls.name)
        c.join_ep(raw,'report')
        cls.reports=json.loads(json.dumps([r['report'] for r in raw]))
        cls.ctl=c
        cls.columns=GatherColumns(c.owners,c.identity)
        cls.packet=dict(paths=c.layer_paths,mode='transfer',epoch=cls.reports[0]['epoch'],
                        columns=cls.columns,owners=c.owners,name=cls.name)
        view=asyncio.run(data.slots.startup(2))
        view['identity']=c.identity
        view['sites']=[dict(rec,
                         sites={n:dict(i.targets[n].facts,reason='ValueError SERVICE_READ_ONLY')
                                for n in EP_ALL}) for rec,i in zip(view['sites'],t.inv,strict=True)]
        cls.view=view

    def test_permit(self):
        census=merge_views([self.view])
        manifest=self.sites[0]['dispatch']['manifest']
        with patch('fault_injection.b3.service_projection_plan.installed',return_value=(manifest,{})):
            scope=paired.route_scope([self.view],census,EP_ALL)
            self.assertEqual(list(scope['targets']),list(EP_ALL))
            self.assertEqual(list(scope['boots']),list(map(str,self.ctl.members)))
            for change in ('drift','missing'):
                view=deepcopy(self.view)
                s=view['sites'][-1]['sites'][self.name]
                if change=='drift':
                    s['witness']='b'*64
                else:
                    del s['dispatch']['column_return']
                with self.assertRaises(ValueError):
                    paired.route_scope([view],census,[self.name])

    def test_commands(self):
        names={rec['internal_name']:n for n,rec in service_public_names().items()}
        for name in EP_ALL:
            for prog in ('dcat','dcatpfi-registry'):
                _,commands=transport.commands(name,names[name],prog)
                self.assertEqual(commands['open'][-1],FILTER['module_glob'])
                self.assertNotEqual(commands['open'][-1],EP_FILTER['module_glob'])
                self.assertEqual(commands['clean'][2],commands['open'][2])
            protocol=ep_shared_samples if name in EP_SHARED else previous_samples if name in EP_PREVIOUS else cases
            self.assertEqual(transport._waves(name),protocol())

    def test_operands(self):
        c=self.ctl
        docs={'cycle-open':dict(active_key=c.current,evidence=dict(operation='ops'),elapsed_seconds=1),
              'cycle-clean':dict(elapsed_seconds=1),
              'cycle-query-0':dict(ranks=[dict(value=dict(report=v))for v in self.reports],
                                   ep_status_samples=[[1,1,1,1]])}
        wave=dict(hits=[40]*4,calls=[40]*4,images=[80]*4)
        spec=next(x for x in contract_rows() if x['name']==self.name)
        checked=audit.consumption(dict(waves=[wave],images=wave['images']),
                    docs.__getitem__,'cycle',spec,self.sites[0]['dispatch'],self.sites,
                    [r['unmodified'] for r in c.held],c.owners,c.layout,columns=self.columns)
        self.assertEqual(checked['source_tokens'],[3,0])
        self.assertEqual(checked['stack_cross_engine'],480)
        self.assertEqual(checked['remote_to_idle'],480)
        self.assertEqual(len(checked['column_returns']),40)
        self.assertEqual(checked['distribution'][2]['from_engine'],[240,0])
        self.assertFalse(checked['persistent'])
        self.assertFalse(checked['all_experts_observed'])

    def test_aggregate_or_rank_substitution(self):
        c=self.ctl
        for field in ('rank','return','active'):
            altered=deepcopy(self.reports)
            if field=='rank':
                altered[3]=altered[0]
            elif field=='return':
                del altered[2]['column_returns'][c.layer_paths[0]]
            else:
                altered[0]['active_pairs']+=1
            with self.assertRaises(ValueError):
                audit.replay(altered,c.members,c.layout,8,**self.packet)
        self.assertEqual(audit.last_read(self.reports,self.reports,c.members,c.layout,8,
                                        packet=self.packet),0)

    def test_single_slot_change(self):
        # Same aggregate codes/scales, different physical intersections.
        split=dict(members=2,codes=1,scales=1,changed=2)
        self.assertEqual(audit.joint_slots([split]),0)
        self.assertEqual(audit.joint_slots([dict(split,changed=1)]),1)
        self.assertEqual(audit.joint_slots([dict(split,changed=1,members=1)]),0)
