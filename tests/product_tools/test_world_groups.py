"""Mock ordered engines and exercise the real bound readers, permit and undo policy."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from test_service_replicas import MockCore
from dcatpfi_tools.service_replicas import ReplicaDiscovery
from dcatpfi_tools.service_discovery import snapshot
from fault_injection.b3.bindings.expert_codes import ExpertCodes, source
from fault_injection.b3.bindings.single import Policy
from fault_injection.b3.bindings.topology import geometry
from fault_injection.b3.service_catalogue import EXPERT_BIT, PROJECTION
from fault_injection.b3.service_worker import Binding, permit
from fault_injection.b3.service_composite import BranchSpec, CompositePlan
from fault_injection.b3.service_text_plan import TextSession


def layer_at(rank, bits):
    def reader(self, mlp_compute_input):
        return self._get_mlp_weights(mlp_compute_input.layer)[0][0].clone()

    algorithm = type(f'AscendW{bits}A8DynamicFusedMoEMethod', (), {
        '_get_mlp_weights': lambda self, layer: ([layer.w13_weight],),
        'apply_gmm1': reader, 'apply_gmm1_act_quant': reader})()
    data = torch.full((2,128,128 if bits == 4 else 512), rank,
                      dtype=torch.int32 if bits == 4 else torch.int8)
    return NS(w13_weight=data, quant_method=NS(quant_method=algorithm))


def bind(row, bits):
    layer = layer_at(row['rank'], bits)
    runner = NS(model=NS(get_submodule=lambda path: layer), prepare_inputs=lambda: None)
    def execute_model(x,intermediate_tensors=None,dummy_run=False,*,is_profile=False):
        return layer.quant_method.quant_method.apply_gmm1(x)
    runner.execute_model = execute_model
    b = Binding(runner,layer,ExpertCodes,None)
    b.site, b.witness = 'model.layers.2.mlp.experts', row['boot']
    spec = BranchSpec(PROJECTION.key,b,((id(layer),'w13_weight'),),('apply_gmm1',))
    policy = Policy(PROJECTION,b.site,b.witness,'BOUNDED_SNAPSHOT')
    plan = CompositePlan.resolve(EXPERT_BIT,row,(spec,),policy)
    return TextSession(plan,runner),layer,layer.w13_weight.clone()


class EngineGroups(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for context in [patch.dict(os.environ, DCAT_DISCOVERY_RUN_ID='c'*32),
                        patch('fault_injection.b3.service_worker.software', return_value={'sha256':'digest'})]:
            context.start()
            self.addCleanup(context.stop)

    async def exercise(self, profile, width, bits):
        engine = MockCore(width)
        with patch.dict(os.environ, DCAT_SERVICE_PROFILE=profile):
            ctl = ReplicaDiscovery(engine,engine.args)
            await ctl.start()
            roster = (await snapshot(ctl,['projection'],phase='startup'))['identity']
        self.assertEqual(len(roster),2*width)
        boots = {str(r['rank']):r['boot'] for r in roster}
        self.assertEqual(len(boots),2*width)
        for row in roster:
            self.assertEqual(set(map(str,row['ep'])),set(boots))
            self.assertEqual(len(row['tp']),width)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()/'permit.json'
            path.write_text(json.dumps(dict(scope='isolated-development', expires=int(time.time())+200,
                boots=boots, targets={EXPERT_BIT:boots})))
            if os.name != 'nt':
                path.chmod(0o400)
            with patch.dict(os.environ,DCAT_SERVICE_TRIAL_FILE=str(path)):
                checks = {permit(EXPERT_BIT,r['boot'],r['rank'],r['ep'],boots) for r in roster}
                self.assertEqual(len(checks),1)
                with self.assertRaisesRegex(ValueError,'SERVICE_TRIAL_GROUP'):
                    permit(EXPERT_BIT,row['boot'],row['rank'],row['tp'],boots)
        sessions = [bind(row,bits) for row in roster]
        for action in ('enable','disable'):
            for stage in ('drained','applied'):
                for session, layer, before in sessions:
                    stamp = dict(service=session.service, owner='host', generation=1, action=action)
                    receipt = session.worker_step(stage,stamp,EXPERT_BIT,operation=action)
                    if stage != 'applied':
                        continue
                    if action == 'enable':
                        method = layer.quant_method.quant_method
                        x = NS(layer=layer, group_list=torch.tensor([1,3]), group_list_type=0)
                        session.runner.execute_model(x,None,True)
                        session.runner.execute_model(x,is_profile=True)
                        self.assertEqual(session.worker_status()['idle_calls'],2)
                        self.assertEqual(session.worker_status()['attempts']['hits'],0)
                        self.assertFalse(torch.equal(session.runner.execute_model(x),before))
                        self.assertEqual(session.worker_status()['attempts']['hits'],1)
                        self.assertEqual(session.worker_status()['persistent_writes'],1)
                    else:
                        self.assertTrue(receipt['restored'] and receipt['bytes_verified'])
                        tile, = receipt['final']['physical_recovery']
                        self.assertEqual(tile['before_sha256'],tile['restored_sha256'])
                        self.assertNotEqual(tile['before_sha256'],receipt['final']['persistent_sha256'][0])
                        self.assertTrue(torch.equal(layer.w13_weight,before))
                        self.assertEqual([receipt[k] for k in ('hooks','leases','bindings','owners')],[0]*4)

    async def test_joint_eight(self):
        await self.exercise('v41',4,4)

    async def test_separate_four(self):
        await self.exercise('q4',2,4)

    async def test_byte_experts(self):
        await self.exercise('v41',4,8)

    def test_illegal_shards(self):
        g = dict(num_attention_heads=32,num_key_value_heads=2,n_routed_experts=384)
        for dp,tp in ((3,4),(2,8),(1,8),(2,4),(1,1)):
            geometry({'geometry':g},tp,dp*tp)
        for tp,ep in ((3,6),(4,20)):
            with self.assertRaisesRegex(ValueError,'PARTITION'):
                geometry({'geometry':g},tp,ep)
        item = layer_at(0,4)
        item.w13_weight = item.w13_weight.to(torch.int8)
        with self.assertRaisesRegex(ValueError,'EXPERT_CODE_STORAGE'):
            source(item)

    def test_tp1_head_direct_and_spurious_gather(self):
        from fault_injection.b3.service_reduction_read import OrderRead
        from fault_injection.b3.service_vocabulary_site import local_reader
        class Processor:
            def _get_logits_normal(self, lm_head):
                logits = self._apply_head(lm_head)
                if lm_head.tp_size > 1:
                    logits = self._gather_logits(logits)
                return logits
        local_reader(Processor())
        x = torch.ones((1,2048), dtype=torch.bfloat16)
        w = torch.zeros((4,2048), dtype=x.dtype)
        w[:,::64] = torch.tensor([256,1,-256,1]*8)
        head = NS(tp_size=1,weight=w,num_embeddings=4,org_vocab_size=4)
        watch = OrderRead(x,w,groups=32,valid=(0,),member=0)
        with watch:
            native = torch.nn.functional.linear(x,w)
        output = watch.deliver(None,native)
        self.assertTrue(watch.review(output,head,sample=False))
        self.assertEqual(watch.gathers,0)
        head.tp_size = 2
        with self.assertRaisesRegex(ValueError,'ORDER_TRIM_LAYOUT'):
            watch.review(output,head,sample=False)

    def test_selector_splits_and_masked_tail(self):
        from fault_injection.b3.bindings.combine import selector_partition
        rows = dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=['a','b'],
                    token_row_ranges={'a':(0,3),'b':(3,7)})
        frame = (rows,dict(a=3,b=4))
        data = torch.arange(28,dtype=torch.float32).view(7,4)
        for total in (7,8,12):
            padded = torch.nn.functional.pad(data,(0,0,0,total-7))
            carried = []
            for rank,local in enumerate(torch.tensor_split(padded,4)):
                out = NS(router_logits=local.clone(),padded_hidden_states_shape=(total,64))
                spans,start = selector_partition(frame,data,out,4,rank,already_parallel=False)
                carried.extend((r.sequence,start+i) for r in spans for i in range(r.start,r.stop))
                if rank==0:
                    out.router_logits[0,0]+=1
                    with self.assertRaisesRegex(ValueError,'SELECTOR_DRIFT'):
                        selector_partition(frame,data,out,4,rank,already_parallel=False)
            self.assertEqual(carried,list(zip('aaabbbb',range(7))))
        chunk=torch.nn.functional.pad(data,(0,0,0,1))[-2:]
        spans,start = selector_partition(frame,chunk,NS(router_logits=chunk),4,3,already_parallel=True)
        self.assertEqual([(s.sequence,s.start,s.stop) for s in spans],[('b',0,1)])
        self.assertEqual(start,0)
