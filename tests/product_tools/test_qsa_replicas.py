"""Real CPU QSA consumers under the isolated dual-engine admission paths."""
from copy import deepcopy
import inspect
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import test_qsa_prebound as fixture
from test_projection_manifest import release
from dcatpfi_tools import service_dedicated_worker as worker
from fault_injection.b3 import service_qsa_replicas as replica
from fault_injection.b3.service_projection_binding import BoundInventory
from fault_injection.b3.service_snapshot_ownership import Owners


class Replicas(unittest.TestCase):
    def setUp(self):
        self.rig = fixture.Prebound()
        self.rig.setUp()
        self.addCleanup(self.rig.doCleanups)
        self.owners = Owners('q', ((0,), (1,)), (0, 1), ('first','second'))

    def make(self, rank):
        rig, _ = self.rig.build(rank)
        runner = rig.runner
        original = runner.execute_model

        def execute(scheduler_output, intermediate_tensors=None, dummy_run=False, *,
                    is_profile=False):
            if scheduler_output.total_num_scheduled_tokens:
                return original(scheduler_output)
        runner.execute_model = execute
        cfg = runner.vllm_config
        cfg.parallel_config = NS(tensor_parallel_size=1, data_parallel_size=2,
                                 enable_expert_parallel=True, pipeline_parallel_size=1)
        text = cfg.model_config.hf_text_config
        text.num_attention_heads = text.num_key_value_heads = 1
        for main, side in rig.layers:
            main.total_num_heads = 2
            main.total_num_kv_heads = 1
        digest, doc = release()
        spec = doc['models']['q4']
        spec['geometry'] = {k:getattr(text,k) for k in spec['geometry']}
        g = dict(run='q', world=[0,1], dp=[0,1], ep=[0,1], worker_rank=0,
                 tp=[rank], engine=rank, rank=rank, profile='q4')
        env = dict(boot=self.owners.boots[rank], rank=rank, tp=[rank], ep=[0,1], profile='q4',
                   replica=g, plugin=False, measure=False, versions={}, hardware='cpu',
                   software={'sha256':'test'}, runtime=replica.deployment(runner))
        cache = BoundInventory(runner, env, env['boot'], digest, spec)
        with patch.object(replica,'runner_signature',return_value=inspect.signature(execute)):
            inv = replica.Inventory(runner, env, cache, rig.ops, names=replica.TRANSIENT)
        return rig, inv

    def test_only_dedicated_scope(self):
        with patch.dict(os.environ, DCAT_DEDICATED_TASK='q4-dp-queries', DCAT_DEDICATED_DP='isolated-q4-2x1'):
            self.assertIs(worker.projection_adapter(),replica)
            self.assertEqual(worker.scope(),replica.TRANSIENT)
            self.assertTrue(set(worker.scope()).isdisjoint(replica.local.PERSISTENT))
            with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-1x2'):
                with self.assertRaisesRegex(ValueError,'DP_QUERY_SCOPE'):
                    worker.scope()

    def test_group_and_real_bindings(self):
        pairs = [self.make(i) for i in range(2)]
        name = replica.TRANSIENT[0]
        env = [inv.identity for _,inv in pairs]
        sites = [inv.discovery([name],self.rig.boots)[name] for _,inv in pairs]
        self.assertTrue(all(s['reason']=='ValueError SERVICE_READ_ONLY' for s in sites))
        self.assertTrue(replica.verify_sites(sites, self.owners, env, name))
        with self.assertRaises(ValueError):
            replica.local.verify_group(sites,[0,1])
        for bad in (sites[:1],sites[::-1],[sites[0]]*2):
            with self.assertRaises(ValueError):
                replica.verify_sites(bad,self.owners,env,name)
        for change in ('slice','tp','boot','engine','manifest','epoch'):
            group, local = deepcopy((sites,env))
            if change=='slice':
                group[1]['ownership'][0]['main']['q'][1] += 1
            if change=='tp':
                group[1]['tp']=[0]
            if change=='boot':
                local[1]['boot']='new'
            if change=='engine':
                local[1]['replica']['engine']=0
            if change=='manifest':
                group[1]['dispatch']['manifest']='foreign'
            if change=='epoch':
                local[1]['replica']['run']='other'
            with self.subTest(change=change),self.assertRaises(ValueError):
                replica.verify_sites(group,self.owners,local,name)
        with self.assertRaises(ValueError):
            replica.verify_sites(sites,self.owners,env,replica.local.PERSISTENT[0])

    def test_before_write_compare_corresponding_shards(self):
        def proofs(group):
            return [dict(rank=r,boot=b,unmodified=dict(sha256=str(i%len(group.tp[0]))*64,
                      index_sha256='d'*64,count=10,bytes=280))
                    for i,(r,b) in enumerate(zip(group.members,group.boots))]
        for width in (1,2,8):
            members = tuple(reversed(range(2*width)))
            group = Owners('job',(members[:width],members[width:]),members,
                           tuple('boot'+str(i) for i in members))
            ok = proofs(group)
            replica.verify_copies(ok, group)
            for k,new in [('sha256','b'*64),('index_sha256','a'*64),('count',1),('bytes',29)]:
                wrong=deepcopy(ok)
                wrong[-1]['unmodified'][k]=new
                with self.assertRaisesRegex(ValueError,'CONTENT'):
                    replica.verify_copies(wrong,group)
            for rows in (ok[1:],ok[::-1],ok+[ok[-1]]):
                with self.assertRaisesRegex(ValueError,'DRAIN'):
                    replica.verify_copies(rows,group)

    def test_local_rows_dummy_and_rearm(self):
        rig, inv = self.make(1)
        scheduler=NS(length=4,num_scheduled_tokens={'first':3,'second':1},total_num_scheduled_tokens=4)
        for g,name in enumerate(replica.TRANSIENT,1):
            target=inv.targets[name]
            binding=replica.ProducerBinding(rig.runner,target,rig.ops)
            stamp=dict(service='q',owner='tester',generation=g,action='enable')
            start=binding.step('drained',stamp,name)
            binding.step('applied',stamp,name)
            try:
                rig.runner.execute_model(scheduler, None, True)
                rig.runner.execute_model(NS(total_num_scheduled_tokens=0,num_scheduled_tokens={}))
                self.assertFalse(binding.snapshot()['readers'])
                for _ in range(2):
                    rig.runner.execute_model(scheduler)
                status=binding.snapshot()
                axis=status['replica_axis']
                self.assertEqual((axis['engine'],axis['dummy'],axis['no_forward']), (1,1,1))
                self.assertEqual([step['counts'] for step in axis['steps']],[[3,1],[3,1]])
                self.assertEqual(len(status['physical_reads']),20)
                self.assertEqual(status['readers'],40)
                self.assertTrue(all(n==8 for n in status['valid_rows'].values()))
                if name=='b3.row10.batch_scale_crowding':
                    self.assertEqual(len(axis['steps'][0]['shared_fields']),20)
                with self.assertRaisesRegex(ValueError,'PROFILE'):
                    rig.runner.execute_model(scheduler,is_profile=True)
            finally:
                stamp['action']='disable'
                binding.step('drained',stamp,name)
                off=binding.step('applied',stamp,name)
            self.assertTrue(off['bytes_verified'] and off['idle_audit'])
            self.assertEqual(off['operands'],start['unmodified'])
            self.assertEqual(binding.snapshot(),dict(idle=True,pins=0))
