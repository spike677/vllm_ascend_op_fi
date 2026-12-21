"""Replacement-generation originals, synthetic packed tensors, no operator restart."""
import asyncio
from contextlib import nullcontext
from copy import deepcopy
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_resident_recheck as audit
from dcatpfi_tools import service_dedicated_worker as worker
from dcatpfi_tools.service_dedicated_gate import save,read_record
from dcatpfi_tools.service_dedicated import PairedControl
from dcatpfi_tools.service_replicas import capture_id
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_scale_write import read_originals
import test_ep_resident as fixture


def fresh(test,variant):
    """Recreate all owners from a different service, not a copy of old bindings."""
    original=fixture.slots.startup
    async def new_boot(width):
        v=await original(width)
        run='d'*32
        v['frontend']['run']=run
        v['operation']=capture_id(v['frontend'],'startup')
        for i in v['identity']:
            i['boot']='new-'+i['boot']
            i['replica']['run']=run
        for key in ('sites','status'):
            for r in v[key]:
                r.update(run=run,boot='new-'+r['boot'])
        return v
    case=fixture.ResidentCases()
    test.addCleanup(case.doCleanups)
    with patch.object(fixture.slots,'startup',new_boot):
        case.setUp()
    case.select(variant)
    return case


def cold(case,origin,*,mutate=lambda x:x):
    """Drive both engine replies in real client order, with reversed TP arrivals."""
    from dcatpfi_tools.b3_public_names import RESIDENT_CODES, RESIDENT_SCALES
    from contextlib import ExitStack
    view=case.view
    folder=case.file.parent
    task=RESIDENT_CODES if origin['name']==fixture.ep.W4_CODE else RESIDENT_SCALES
    digest=fingerprint(origin)
    records=[]
    private=NS(root=folder,accepted=0,completed=0,inflight=0,quarantined=False,failed=False)
    async def barrier(census,op):
        return {0:dict(run=census['run'],api=0,pid=view['api_pid'],boot=view['api_boot'],inflight=0,complete=0,accepted=0,
                       unfinished=0,failed=False,query=dict(operation=op,run=census['run']))}
    private.confirm=barrier

    def bind(i):
        x=case.owners[i]
        info=dict(view['status'][i],encoder=dict(request_inputs=0,caches=dict(encoder_outputs=0)),
                  synchronized=True)
        def status(stage,data):
            assert stage=='status' and data==dict(boots=case.boots)
            return deepcopy(info)
        return NS(_dcat_resident=x,_dcat_service_identity=x.args[2],model_runner=x.args[1],
                  dcat_service=status)
    group=[bind(i) for i in range(4)]
    async def rpc(stage):
        return [w.dcat_service(stage,dict(boots=case.boots)) for w in group]
    async def call(method,*payload):
        records.append(method)
        if method=='is_running':
            return [True,True]
        if method in ('is_scheduler_paused','has_work'):
            return [False,False]
        assert method=='collective_rpc' and payload[0]=='dcat_resident_readback'
        assert len(payload[2])==1 and payload[3] is None
        data,=payload[2]
        result=[]
        for engine in view['frontend']['engines']:
            rows=[worker.DedicatedWorker.dcat_resident_readback(w,data) for w in reversed(group)
                  if w._dcat_service_identity['replica']['engine']==engine]
            result.append(rows)
        return mutate(result)
    client=NS(call_utility_all_async=call)
    d=NS(front=view['frontend'],groups=case.census['tp'],engine=NS(engine_core=client),
         client=client,args=None)
    control=NS(gate=private,d=d,service=case.ctx.service,census=case.census,current=None,
               failure=None,resident=True,generation=0,timeout=150,rpc=rpc,boots=case.boots,
               members=case.ranks,identity=[w._dcat_service_identity for w in group],
               resident_names=(origin['name'],),v41=False)
    control.cache_ready=lambda row,empty:PairedControl.cache_ready(control,row,empty=empty)
    save(folder/'resident-origin.json',origin)
    with ExitStack() as ctx:
        ctx.enter_context(patch.dict(os.environ,{audit.ENV:digest,'DCAT_DEDICATED_TASK':task,
            'DCAT_DEDICATED_DP':'isolated-q4-2x2','DCAT_DEDICATED_RECOVERY':fixture.ep.POLICY}))
        ctx.enter_context(patch.object(worker,'environment',return_value=folder))
        ctx.enter_context(patch.object(audit,'frontend',return_value=d.front))
        ctx.enter_context(patch.object(audit,'lease',return_value=nullcontext(True)))
        summary=asyncio.run(audit.compare_start(control,view,digest))
        assert records.count('collective_rpc')==1
        assert not (folder/'open').exists() and not (folder/'permit.json').exists()
        assert not (folder/'hold').exists()
        doc=read_record(folder/'resident-read.json')
        assert doc['summary']==summary
        return doc


class ColdOriginals(unittest.TestCase):
    def test_read_only_under_both_contracts(self):
        case=fresh(self,fixture.ep.W4_CODE)
        x=case.owners[0]
        def capture(name):
            return read_originals(*x.args,expected=x.expected,name=name)
        first=capture(fixture.ep.W4_CODE)
        scales=capture(fixture.ep.SCALE_NAME)
        self.assertEqual(len(first),40)
        self.assertEqual(first,capture(fixture.ep.W4_CODE))
        self.assertEqual(list(first[0]['fields']['w13']),['w13_weight'])
        self.assertEqual(list(scales[0]['fields']['w13']),['w13_weight_scale'])
        self.assertNotEqual(first[0]['protected'],scales[0]['protected'])
        wrong=deepcopy(x.expected)
        wrong['layers'][-1]['physical_ids'].reverse()
        with self.assertRaisesRegex(ValueError,'EP_REBIND_PLACEMENT'):
            read_originals(*x.args,expected=wrong,name=fixture.ep.W4_CODE)
        self.assertEqual(x.status(),(None,dict(idle=True,pins=0)))

    def test_no_empty_declaration(self):
        for value in ('','A'*64,'a'*63):
            with patch.dict(os.environ,{audit.ENV:value}):
                with self.assertRaisesRegex(ValueError,'EP_REBIND_DIGEST'):
                    audit.declared()


def compare_case(test, cycle, variant):
    """Exercise the real cold path once. Recheck failures from identical archived data."""
    from tools.service_validation.paired_resident import recovery_reference, review_replacement
    origin=recovery_reference(cycle,variant=variant)
    child=unittest.TestCase()
    try:
        case=fresh(child,variant)
        doc=cold(case,origin)
        view=case.view
        census=case.census
    finally:
        child.doCleanups()
    summary=review_replacement(cycle,view,doc,variant=variant)
    test.assertFalse(summary['recovery_proven'] or summary['counts_as_online_clean'] or
                     summary['qualification_granted'] or summary['release_allowed'])
    test.assertEqual([row['fields'] for row in summary['owners']],[80]*4)
    test.assertEqual([row['layers'] for row in summary['owners']],[40]*4)
    test.assertTrue(summary['originals_match'])
    test.assertIn('new_inference_both_engines',summary['pending'])
    digest=fingerprint(origin)
    old=cycle['apis'][0]
    test.assertRaisesRegex(ValueError,'GENERATION',audit.verify_origin,
                           origin,old,fixture.slots.merge_views([old]),digest,variant)
    for cause in ('worker','api','layout','boot_order'):
        fake=deepcopy(view)
        if cause=='worker':
            fake['identity'][3]['boot']=old['identity'][0]['boot']
        elif cause=='api':
            fake['api_boot']=old['api_boot']
        elif cause=='layout':
            fake['sites'][0]['projection_inventory']['expert_slots']['layers'][39]['physical_ids'].reverse()
        else:
            fake['identity'][3]['replica']['dp'].reverse()
        test.assertRaisesRegex(ValueError,'GENERATION|DEPLOYMENT',audit.verify_origin,
                               origin,fake,census,digest,variant)
    for cause in ('missing','duplicate','engine','target','protected','sync','delta','binding'):
        rows=deepcopy(doc['workers'])
        last=rows[-1]
        if cause=='missing':
            rows.pop()
        elif cause=='duplicate':
            rows[-1]=deepcopy(rows[0])
        elif cause=='engine':
            last['engine']=0
        elif cause=='target':
            damaged=next(iter(last['layers'][-1]['fields']['w2'].values()))
            damaged['sha256']='f'*64
        elif cause=='protected':
            last['layers'][0]['protected']='e'*64
        elif cause=='sync':
            last['synchronized']=False
        elif cause=='delta':
            last['layers'][-1]['physical_ids'].reverse()
        else:
            last['inventory']=old['sites'][-1]['projection_inventory']['expert_slots']['sha256']
        test.assertRaisesRegex(ValueError,'EP_REBIND_',audit.checked_fields,origin,view,rows,
                               doc['hold']['operation'])
