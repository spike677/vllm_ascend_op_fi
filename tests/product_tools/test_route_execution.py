"""R3 declared AllGather roles through both clients. Only the transport and NPU stack are simulated."""
import asyncio
from contextlib import ExitStack, contextmanager
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from dcatpfi_tools import service_dedicated as control, service_dedicated_worker as worker
from dcatpfi_tools.b3_public_names import service_public_names
from dcatpfi_tools.service_replicas import merge_views
from fault_injection.b3.service_expert_binding import ROUTE_NAMES
from tools.service_validation import ep_route_review
import test_declared_service as declared
import test_ep_stack_call as stack
import test_expert_slots as slots
import test_service_replicas as groups
import test_text_execution as entry
import test_visual_execution as visual


class Routes(unittest.TestCase):
    command = visual.Images.command
    grant_only = visual.Images.grant_only
    remove_grant = visual.Images.remove_grant
    barrier = entry.Entry.barrier
    async def utility(self, method, *args):
        self.rpc_methods.append(method)
        return await entry.Entry.utility(self, method, *args)

    def setUp(self):
        release = declared.Declared()
        self.addCleanup(release.doCleanups)
        release.setUp()
        self.selection = release.select(release.doc)
        self.root = root = release.dir
        self.grant = root/'grant.json'
        original=groups.MockCore.worker
        def member(core,engine,local,stage,data):
            row=original(core,engine,local,stage,data)
            if stage=='identity':
                row['identity']['model_release']=self.selection.receipt
            return row
        with patch.object(groups.MockCore,'worker',member):
            self.view = view = asyncio.run(slots.startup(2))
        self.enterContext(patch.dict(os.environ, DCAT_SERVICE_TRIAL_FILE=str(self.grant),
            DCAT_B3_OPERATIONS=str(root/'ops'), DCAT_EP_DETAIL='acceptance',
            DCAT_DISCOVERY_RUN_ID=view['frontend']['run']))
        os.environ.pop('DCAT_CAPABILITY_DEPLOYMENT',None)
        self.assertNotIn('DCAT_DEDICATED_TASK',os.environ)
        self.enterContext(patch.object(control,'lease',entry.in_process))
        self.enterContext(patch.object(control,'frontend',return_value=view['frontend']))
        self.enterContext(patch.object(worker,'environment',return_value=root))
        self.enterContext(patch.object(worker,'worker',return_value=dict(request_inputs=0,caches=dict(encoder_outputs=0))))
        self.enterContext(patch.object(torch,'npu',NS(synchronize=lambda:None,current_stream=lambda:NS(npu_stream=1)),create=True))
        fixture = slots.ExpertScaleReview('test_ep4_gather_tensor_receipts')
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.column_env()
        self.hosts = {}
        self.calls = []
        self.rpc_methods = []
        self.manifest = os.environ['DCAT_MODEL_SHA256']
        self.paused = False
        self.fail_stage = None
        self.nonce = 0
        self.cycles = []
        for i,x in enumerate(view['identity']):
            self.assertEqual(x['model_release'],self.selection.receipt)
            (cache,runner,identity,_),_,_=slots.owner_fixture(2,i,view=view,sp=False,columns=True)
            runner.vllm_config.parallel_config=groups.parallel(2,x['replica']['engine'])
            ops=NS(**vars(sys.modules['torch_npu']))
            inv=worker.route_inventory(NS(model_runner=runner),identity,cache,ops)
            host=worker.DedicatedWorker()
            host.rank=x['replica']['worker_rank']
            host.model_runner=runner
            host._dcat_service_identity=x
            host._dcat_combined_mode=True
            host._dcat_combined_names=worker.scope()
            host._dcat_routes=inv
            reader=NS(owner=NS(identity=x,runner=runner,rank=x['rank']),
                      inventory=inv,sites={s.layer:s for s in inv.layers},column=inv.layers[0].module.moe_config.dp_group)
            # Save this Worker's simulated framework modules, including its own operators.
            with ExitStack() as bindings:
                fake=stack.Replay(reader,bindings)
                modules={k:v for k,v in sys.modules.items() if k.startswith(('vllm.', 'vllm_ascend.'))}
                modules['torch_npu']=ops
                self.hosts[x['rank']]=host,fake,modules,torch.ops._C_ascend
        census=merge_views([view])
        owners=stack.Owners.bind(census,view['identity'])
        boots={str(r):b for r,b in zip(owners.members,owners.boots,strict=True)}
        self.groups=census['tp']
        async def rpc(stage,**data):
            return [self.local(r,'dcat_service',stage,dict(boots=boots,**data)) for r in owners.members]
        client=NS(call_utility_all_async=self.utility)
        discovery=NS(front=view['frontend'],groups=self.groups,members=owners.members,identity=view['identity'],
                     client=client,engine=NS(engine_core=client),rpc=rpc,args=None,boots=boots)
        self.gate=gate=NS(root=root,index=0,local=discovery,inflight=0,completed=0,confirm=self.barrier,quarantined=False)
        gate.abort=lambda reason:control.PairGate.abort(gate,reason)
        control.save(root/'open',dict(run=census['run']))
        self.ctrl=control.PairedControl(gate,census)
        self.assertEqual(self.ctrl.route_names,set(ROUTE_NAMES))
        self.assertEqual(self.ctrl.model_release,self.selection.receipt)
        self.table={v['internal_name']:k for k,v in service_public_names(model='q4').items()
                    if v['internal_name'] in ROUTE_NAMES}
        self.assertEqual(set(self.table),set(ROUTE_NAMES))

    @contextmanager
    def context(self,rank):
        host,fake,modules,ascend=self.hosts[rank]
        with entry.fixture.framework_modules(modules), patch.object(torch.ops,'_C_ascend',ascend), \
                patch.object(stack.route_call,'local_schedule',lambda *a:stack.frame(fake.engine)), \
                patch.object(stack.route_call.RouteLayers,'page_class',lambda *a,**kw:stack.Pages(fake.engine,False)):
            yield host,fake

    def local(self,rank,method,stage,data):
        with self.context(rank) as (host,_):
            return entry.wire(getattr(host,method)(stage,entry.wire(data)))

    def test_stale_member_manifest_prevents_command(self):
        from fault_injection.b3.service_model_manifest import check_members
        for i in (0,len(self.ctrl.members)-1):
            stale=entry.wire(self.ctrl.identity)
            stale[i].pop('model_release')
            with self.assertRaisesRegex(ValueError,'MODEL_MANIFEST_WORKER_RELEASE'):
                check_members(stale)
        self.assertFalse(self.rpc_methods)

    def test_declared_route_switches(self):
        previous=None
        for name in ROUTE_NAMES:
            self.sim=NS(sites={r:h._dcat_routes.targets[name].facts for r,(h,*_) in self.hosts.items()})
            for registry in (False,True):
                self.grant_only(name)
                opened=self.command(name,registry,0)
                key=opened['active_key']
                self.assertEqual(key['name'],name)
                self.assertEqual(opened['model_release'],self.selection.receipt)
                self.remove_grant()
                self.assertTrue((self.root/'open').exists() and not self.paused)
                if previous:
                    bad=asyncio.run(self.ctrl.command('clean',dict(expected=previous)))
                    self.assertEqual(bad['code'],'SERVICE_CLEAN_GENERATION_MISMATCH')
                    self.assertEqual(self.ctrl.current,key)
                previous=key
                for r in self.ctrl.members:
                    with self.context(r) as (host,fake), torch.inference_mode():
                        fake.calls.clear()
                        for layer in fake.layers*2:
                            layer.forward()
                        self.assertEqual(fake.calls,['W13','W2','merge']*len(fake.layers)*2)
                self.gate.completed+=2
                status=self.command(name,registry,1)
                self.assertEqual(status['active_key'],key)
                data=[x['value']['report'] for x in status['ranks']]
                paths=list(self.ctrl.layer_paths)
                self.assertEqual(status['model_release'],self.selection.receipt)
                self.assertEqual(paths,[s.path for s in self.hosts[self.ctrl.members[0]][0]._dcat_routes.layers])
                self.assertTrue(all(r['attempts']['consumed']==r['attempts']['hits'] for r in data))
                self.assertGreater(sum(r['attempts']['consumed'] for r in data),0)
                for i,r in enumerate(data):
                    self.assertEqual(r['remote_to_idle'],r['active_pairs'] if self.hosts[self.ctrl.members[i]][1].engine else 0)
                self.assertGreater(sum(r['remote_to_idle'] for r in data),0)
                layout=self.ctrl.layout
                k=self.ctrl.topk
                self.assertEqual([x['rank'] for x in status['ranks']],list(self.ctrl.members))
                self.assertTrue(all(r['steps']==2 and not r['first_failure'] and list(r['by_path'])==paths for r in data))
                end=self.command(name,registry,2)
                self.assertTrue(end['recovery_proven'] and not self.ctrl.current)
                self.assertEqual(end['model_release'],self.selection.receipt)
                ev=end['evidence']
                final=[r['final'] for r in ev['applied']]
                self.assertEqual(ep_route_review.last_read(data,ev['prepared_workers'],final,
                    owners=self.ctrl.owners,layout=layout,k=k,epoch=data[0]['epoch'],name=name,paths=paths),0)
                for h,*_ in self.hosts.values():
                    audit=h._dcat_binding.audit()
                    self.assertTrue(audit['idle_audit'] and audit['bytes_verified'] and not audit['hooks'])
                idle=asyncio.run(self.ctrl.rpc('status'))
                self.assertEqual(len(idle),len(self.ctrl.members))
                self.assertTrue(all(w['binding'] is None and w['report']['idle'] for w in idle))
                self.assertTrue((self.root/'open').exists() and not self.gate.quarantined and not self.paused)
                self.cycles.append(dict(program='dcatpfi-registry' if registry else 'dcat',internal=name,
                     model=self.manifest,prior_clean_rejected=bool(self.cycles),
                     public=self.table[name],generation=key['key'][2],paths=paths,members=self.ctrl.members,
                     reads=[r['readers'] for r in data],consumed=[r['attempts']['consumed'] for r in data],
                     idle=[r['remote_to_idle'] for r in data],clean=True))
        self.assertEqual([r['generation'] for r in self.cycles],[1,2,3,4])
        for method in ('reset_encoder_cache','reset_prefix_cache','pause_generation','resume_scheduler'):
            self.assertEqual(self.rpc_methods.count(method),len(self.cycles)*2,method)
