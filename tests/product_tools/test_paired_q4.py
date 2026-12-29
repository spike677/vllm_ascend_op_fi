"""Native DP2xTP2 input and complete ordered census. No device or permission."""
from copy import deepcopy
import json
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from dcatpfi_tools.service_dedicated_gate import ANOMALY, ENTRY
from dcatpfi_tools.service_discovery import snapshot
from dcatpfi_tools.service_replicas import ReplicaDiscovery
from tools.service_validation import paired_q4 as trial
from test_service_replicas import MockCore


class Service(MockCore):
    def worker(self,engine,local,stage,data):
        row=super().worker(engine,local,stage,data)
        if stage=='identity':
            ident=row['identity']
            ident['runtime'].update(capacity=32,runner='v2',eager=True,prefix=True,
                asynchronous=True,pp=1,pcp=1,dcp=1,dbo=False,lora=False,external_kv=False,
                speculative=False,max_model_len=1048576,max_batched_tokens=4096)
            ident['software']['sha256']='b'*64
        return row


class Deployment(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.run_id='c'*32
        with patch.dict(os.environ,DCAT_SERVICE_PROFILE='q4',DCAT_DISCOVERY_RUN_ID=self.run_id), \
             patch('fault_injection.b3.service_worker.software',return_value={'sha256':'b'*64}):
            engine=Service()
            engine.args.port=19789
            ctl=ReplicaDiscovery(engine,engine.args)
            await ctl.start()
            view=await snapshot(ctl,['projection'],phase='startup')
        self.entry=NS(served_model_name=[trial.SERVED],host='127.0.0.1',port=19789,api_server_count=1,middleware=[ANOMALY,ENTRY])
        self.cfg=NS(enforce_eager=True,enable_prefix_caching=True,enable_expert_parallel=True,
                    tensor_parallel_size=2,data_parallel_size=2,data_parallel_size_local=2,
                    pipeline_parallel_size=1,decode_context_parallel_size=1,
                    prefill_context_parallel_size=1,enable_dbo=False,speculative_config=None,
                    max_num_seqs=32,max_num_batched_tokens=4096,max_model_len=1048576,
                    gpu_memory_utilization=0.9,async_scheduling=None,
                    additional_config=dict(enable_cpu_binding=True,multistream_overlap_shared_expert=True,
                        enable_shared_expert_dp=True,msmonitor_use_daemon=True))
        self.expected=trial.configuration(self.entry,self.cfg)
        view.update(dedicated=True,dedicated_ingress=dict(self.expected['ingress'],runtime_checked=True))
        self.apis=json.loads(json.dumps([view]))

    def check(self,apis):
        return trial.startup(apis,run=self.run_id,installed='b'*64,expected=self.expected)

    def test_deployment_name(self):
        for alias in ('acceptance',['acceptance'],[trial.SERVED,'acceptance'],None):
            self.entry.served_model_name=alias
            with self.subTest(alias=alias),self.assertRaisesRegex(ValueError,'PAIRED_INGRESS'):
                trial.configuration(self.entry,self.cfg)
        self.entry.served_model_name=trial.SERVED
        self.assertEqual(trial.configuration(self.entry,self.cfg),self.expected)

    def test_batched_token_profiles(self):
        for limit in (4096,8192):
            args=trial.arguments('/local',19789,max_batched_tokens=limit)
            self.assertEqual(args[args.index('--max-num-batched-tokens')+1],str(limit))
            self.cfg.max_num_batched_tokens=limit
            self.expected=trial.configuration(self.entry,self.cfg)
            for worker in self.apis[0]['identity']:
                worker['runtime']['max_batched_tokens']=limit
            self.check(self.apis)
        for limit in (0,4097,8192.0,'8192',16384):
            self.cfg.max_num_batched_tokens=limit
            with self.assertRaisesRegex(ValueError,'PAIRED_CONFIG'):
                trial.configuration(self.entry,self.cfg)
            with self.assertRaisesRegex(ValueError,'PAIRED_BATCH_LIMIT'):
                trial.arguments('/local',19789,max_batched_tokens=limit)

    def test_paired(self):
        seen=self.check(self.apis)
        self.assertEqual(len(seen['ep']),4)
        self.assertEqual(len(seen['tp']),2)
        self.assertNotEqual(seen['ep'],seen['tp'][0]+seen['tp'][1])
        self.assertFalse(seen['qualification_granted'] or seen['control_enabled'])
        self.assertTrue(seen['async_scheduling'])
        self.expected['asynchronous']=False
        with self.assertRaisesRegex(ValueError,'PAIRED_EFFECTIVE'):
            self.check(self.apis)

    def test_invalid(self):
        for fault in ('missing','repeated','order','stale','limit','capacity','backup','middleware','api'):
            data=deepcopy(self.apis)
            view=data[0]
            workers=view['identity']
            if fault=='missing':
                workers.pop()
            if fault=='repeated':
                workers[-1]=deepcopy(workers[-2])
            if fault=='order':
                workers[3]['replica']['dp'].reverse()
            if fault=='stale':
                for w in workers:
                    w['software']['sha256']='a'*64
            if fault=='limit':
                for w in workers:
                    w['runtime']['max_batched_tokens']=8192
            if fault=='capacity':
                for w in workers:
                    w['runtime']['capacity']=w['capacity']=8
            if fault=='backup':
                view['frontend']['port']=8182
            if fault=='middleware':
                view['dedicated_ingress']['outer_to_inner'].reverse()
            if fault=='api':
                view['frontend']['api_count']=2
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                self.check(data)

    def test_audit(self):
        self.check(self.apis)
        view=self.apis[0]
        rows=[dict(rank=w['rank'],ok=True,boot=w['boot'],
                   value=dict(owner=None,report=dict(idle=True,pins=0))) for w in view['identity']]
        data=dict(exit_code=0,active_key=None,service=self.run_id,inflight=0,identity=view['identity'],ranks=rows)
        trial.audit(data,self.apis)
        for bad in (rows[:-1],rows[::-1],rows[:2]*2,rows[:-1]+[dict(rows[-1],boot='expired')]):
            with self.assertRaises(ValueError):
                trial.audit(dict(data,ranks=bad),self.apis)
        rows[-1]['value']['report']['pins']=1
        with self.assertRaisesRegex(ValueError,'PAIRED_IDLE'):
            trial.audit(data,self.apis)

    def test_parser_limits(self):
        for port in (8181,8182,0,True):
            with self.assertRaisesRegex(ValueError,'PRIVATE_PORT'):
                trial.arguments('/model',port)
        for key,value in (('max_num_seqs',8),('enable_prefix_caching',False),
                          ('speculative_config',dict(method='mtp')),('tensor_parallel_size',1)):
            with patch.object(self.cfg,key,value),self.assertRaisesRegex(ValueError,'PAIRED_CONFIG'):
                trial.configuration(self.entry,self.cfg)
