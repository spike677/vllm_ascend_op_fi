"""Four-Worker discovery and trial-receipt reconciliation. No live grant."""
import asyncio
from copy import deepcopy
import hashlib
import json
from unittest.mock import patch
import unittest

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_admission import location_identity
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_expert_binding import (ADAPTER,EP_FILTER,ROUTE_METHOD,
    ROUTE_NAMES,W13_MODULE,routing_reader)
from fault_injection.b3.service_expert_ownership import Placement
from fault_injection.b3.service_expert_storage import OFFSETS
from fault_injection.b3.service_reader_bindings import grouped_readers
from tools.service_validation import paired_q4 as paired
import test_paired_q4

MANIFEST='e'*64


def attach(view,census,*,depth=None):
    ep=census['ep']
    placement=Placement.contiguous(epoch='owned',members=ep,experts=256)
    plan=dict(service=census['run'],epoch='owned',ep=ep,logical_count=256,
              physical_to_logical=list(placement.physical_to_logical),
              slots=[list(x) for x in placement.slots])
    for rec,identity in zip(view['sites'],view['identity'],strict=True):
        r=rec['rank']
        slots=plan['slots'][ep.index(r)]
        mapping=[slots.index(e) if e in slots else -1 for e in range(256)]
        owner=dict(rank=r,ep=ep,boot=rec['boot'],slots=len(slots),mapping=mapping,epoch='owned',
                   placement=placement.identity,layout='whole_expert',split_intermediate=False)
        site='language_model.model.layers.'+W13_MODULE
        for name in ROUTE_NAMES:
            spec=CONTRACTS[name]
            dispatch=dict(manifest=MANIFEST,adapter=ADAPTER,required='AllGather/count',
                          partial_scope=True,domain='allgather_source_to_local_slot.1',filter=EP_FILTER,
                          recovery='temporary_route',variant=spec.version,mode=spec.mode,paths=[site.replace('*.','')],
                          routing_reader=routing_reader(spec),fused=[True],readers=grouped_readers([True]),
                          placement=plan,experts=256,k=8,protected_offsets=list(OFFSETS),
                          map_element_bytes=4,opaque_activation_layers=[],
                          unit='route_score' if spec.mode=='router_round' else 'merge_probability')
            if depth is not None:
                from fault_injection.b3.service_expert_binding import FILTER,ROUTE_AXIS
                site='language_model.model.layers.'+FILTER['module_glob']
                dispatch.update(layer_axis=ROUTE_AXIS,filter=FILTER,layers=list(range(depth)),
                    paths=[site.replace('*.',str(i)+'.') for i in range(depth)],
                    fused=[True]*depth,readers=grouped_readers([True]*depth))
            ticket=fingerprint([name,owner,dispatch])
            digest=location_identity(identity,site,ROUTE_METHOD,owner,dict(ticket=ticket,dispatch=dispatch))
            rec['sites'][name]=dict(site=site,rank=r,tp=identity['tp'],ticket=ticket,witness=digest,
                                    method=ROUTE_METHOD,reason='ValueError SERVICE_READ_ONLY',
                                    role=spec.role.key,dispatch=dispatch,ownership=owner)


class Replay(unittest.TestCase):
    def setUp(self):
        case=test_paired_q4.Deployment('test_paired')
        asyncio.run(case.asyncSetUp())
        self.apis=case.apis
        attach(self.apis[0],case.check(self.apis))
        self.census=case.check(self.apis)
        p=patch('fault_injection.b3.service_projection_plan.installed',return_value=(MANIFEST,{}))
        p.start()
        self.addCleanup(p.stop)

    def scope(self,views):
        return paired.route_scope(views,self.census,ROUTE_NAMES)

    def test_routing_axis_is_bound_to_grant_recipe_and_both_commands(self):
        from types import SimpleNamespace
        from dcatpfi_tools.service_control import site_recipe
        from dcatpfi_tools.b3_public_names import service_public_names
        from fault_injection.b3.service_expert_binding import FILTER,ROUTE_AXIS
        from tools.service_validation import paired_routes
        before=self.scope(self.apis)
        api=self.apis[0]
        attach(api,self.census,depth=40)
        selected=self.scope(self.apis)
        for name in ROUTE_NAMES:
            self.assertNotEqual(before['targets'][name],selected['targets'][name])
            public,=[key for key,v in service_public_names().items() if v['internal_name']==name]
            paths=paired_routes.routing_paths(api,name)
            self.assertEqual(len(paths),40)
            for command in ('dcat','dcatpfi-registry'):
                _,argv=paired_routes.commands(name,public,command,api=api)
                self.assertEqual(argv['open'][-1],FILTER['module_glob'])
            facts={str(w['rank']):w['sites'][name] for w in api['sites']}
            site=api['sites'][0]['sites'][name]['site']
            readers=grouped_readers([True]*40)
            ctl=SimpleNamespace(current=None,grouped=True,ep_routing=True,route_axis=ROUTE_AXIS,
                                members=api['members'],layer_paths=paths)
            identity=dict(runtime=dict(model_role='qkv'))
            choice=dict(name=name,site=site,discovery=facts,readers=readers)
            recipe=site_recipe(ctl,name,identity,choice)
            ctl.current=dict(name=name,site=site)
            ctl.pinned=dict(site=site,readers=readers)
            self.assertEqual(site_recipe(ctl,name,identity,ctl.current),recipe)
            ctl.pinned['readers']=grouped_readers([True])
            with self.assertRaisesRegex(RuntimeError,'SERVICE_ROUTE_READERS'):
                site_recipe(ctl,name,identity,ctl.current)
        api['sites'][-1]['sites'][name]['dispatch']['paths'].pop()
        with self.assertRaises(ValueError):
            self.scope(self.apis)

    def test_engine_order_and_permit(self):
        expected=self.scope(self.apis)
        self.assertEqual(tuple(expected['boots']),('15','7','19','11'))
        body=dict(expected,scope='isolated-development',expires=10)
        digest=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
        def validate(doc):
            paired.check_route_permit(self.apis,self.census,ROUTE_NAMES[0],doc)
        record=dict(body,sha256=digest)
        validate(record)
        wire=json.dumps(body,indent=2).encode()+b'\n'
        original=dict(body,sha256=hashlib.sha256(wire).hexdigest())
        paired.check_route_permit(self.apis,self.census,ROUTE_NAMES[0],original,wire=wire)
        for invalid in (None,wire.rstrip(),wire+b' '):
            with self.assertRaisesRegex(ValueError,'PAIRED_PERMIT_SHA'):
                paired.check_route_permit(self.apis,self.census,ROUTE_NAMES[0],original,wire=invalid)
        duplicate=b'{"scope":"isolated-development",'+wire[1:]
        with self.assertRaisesRegex(ValueError,'DUPLICATE_FIELD'):
            paired.verify_grant(dict(original,sha256=hashlib.sha256(duplicate).hexdigest()),duplicate,'BAD')
        with self.assertRaisesRegex(ValueError,'PAIRED_PERMIT_SHA'):
            validate(dict(record,expires=11))
        record['targets'][ROUTE_NAMES[1]].pop('11')
        with self.assertRaisesRegex(ValueError,'PAIRED_PERMIT_TARGETS'):
            validate(record)

    def test_missing_rank_stale_site_wrong_shard(self):
        for case in ('missing','changed','stale','order','slot','placement','selector','partial'):
            views=deepcopy(self.apis)
            proof=views[0]['sites'][-1]['sites'][ROUTE_NAMES[1]]
            if case=='missing':
                views[0]['sites'].pop()
            elif case=='changed':
                proof['ticket']='c'*64
            elif case=='stale':
                views[0]['sites'][-1]['boot']='previous'
            elif case=='order':
                views[0]['sites'].reverse()
            elif case=='slot':
                proof['ownership']['mapping']=[-1]*256
            elif case=='placement':
                proof['ownership']['placement']='d'*64
            elif case=='partial':
                views[0]['sites'][-1]['sites'].pop(ROUTE_NAMES[1])
            else:
                proof['dispatch']['routing_reader']['replacement']='other'
            with self.subTest(case=case),self.assertRaises(ValueError):
                self.scope(views)
