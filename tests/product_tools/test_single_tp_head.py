"""Exercise R4 head dispatch in a single real rank domain, without any EP metadata."""
from types import SimpleNamespace
import inspect
import os
import sys
import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from dcatpfi_tools import service_dedicated_worker as w
from fault_injection.b3 import service_head_replica as h, service_worker
from test_head_replica import Runner, batch, text
from test_service_replicas import group


class SingleHead(unittest.TestCase):
    def setUp(self):
        c=text.Replica()
        self.addCleanup(c.doCleanups)
        c.setUp()
        self.enterContext(patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-tp-head',
            DCAT_DEDICATED_DP='isolated-q4-1x2',DCAT_SERVICE_PROFILE='q4-tp2',
            DCAT_HEAD_DELIVERY_SAMPLE='1'))
        self.enterContext(patch.object(h,'runner_signature',lambda r,**kw:inspect.signature(r.execute_model)))
        self.enterContext(patch('fault_injection.b3.service_qsa_input._digest',lambda m:m.sha))
        self.enterContext(patch.object(torch,'npu',SimpleNamespace(mem_get_info=lambda *a:(4<<30,8<<30),
            synchronize=lambda:None),create=True))
        self.ids=[]
        self.runners=[]
        for rank in range(2):
            x=deepcopy(c.ids[rank])
            del x['replica']
            r=Runner(group([0,1],rank),0)
            pc=r.vllm_config.parallel_config
            pc.data_parallel_size=1
            pc.enable_expert_parallel=False
            r.vllm_config.scheduler_config.max_num_seqs=8
            x.update(profile='q4-tp2',tp=[0,1],ep=None,rank=rank,runtime=h.deployment(r),capacity=8)
            self.ids.append(x)
            self.runners.append(r)
        self.boots={str(x['rank']):x['boot'] for x in self.ids}

    def test_assignment(self):
        self.assertEqual(w.scope(),h.NAMES)
        for env in (dict(DCAT_DEDICATED_DP='isolated-q4-2x2'),dict(DCAT_SERVICE_PROFILE='q4')):
            with patch.dict(os.environ,env),self.assertRaisesRegex(ValueError,'^DP2_(HEAD_TP2_ONLY|PAIRED_TASK_SCOPE)$'):
                w.scope()

    @torch.inference_mode()
    def test_prepare_deliver_restore(self):
        discovery=[]
        for i,r in enumerate(self.runners):
            x=self.ids[i]
            with patch.dict(sys.modules,r.loaded):
                inv=h.Inventory(r,x,single=True)
                self.assertFalse(inv.errors)
                with self.assertRaisesRegex(Exception,'HEAD_TP2_REQUEST'):
                    w.head_sites(inv,h.NAMES,dict(self.boots,**{str(i):'stale'}))
                rows=w.head_sites(inv,h.NAMES,self.boots)
                self.assertTrue(all(rec.get('reason')=='ValueError SERVICE_READ_ONLY'
                                    and 'permit' not in rec and 'replica' not in rec for rec in rows.values()),rows)
                discovery.append(rows)
                for n,name in enumerate(h.NAMES,1):
                    rec,obj,adapter=inv.target(name)
                    before=r.head.weight.clone()
                    r.processor.sentinel=name==h.NONFINITE_NAME
                    binding=service_worker.Binding(r,obj,adapter,inv,role=h.CONTRACTS[name].role)
                    binding.site=rec['site']
                    self.assertEqual(binding.before,rec['replica'])
                    stamp=dict(service='c'*32,owner='dcat-'+'a'*32,generation=n,action='enable')
                    binding.step('drained',stamp,name)
                    self.assertTrue(torch.equal(r.head.weight,before))
                    binding.step('applied',stamp,name)
                    for k in range(2):
                        r.sample(torch.ones(1,512,dtype=torch.bfloat16),batch(0,slots=(k,),sequence=str(k)))
                    report=w.ready(binding,r)
                    self.assertEqual(report['replica_axis']['delivery_sample']['rank'],i)
                    self.assertEqual(report['replica_axis']['sampled'],2)
                    off=dict(stamp,action='disable')
                    binding.step('drained',off,name)
                    self.assertTrue(binding.step('applied',off,name)['bytes_verified'])
                    self.assertTrue(torch.equal(before,r.head.weight))
        for name in h.NAMES:
            rows=[d[name] for d in discovery]
            self.assertEqual(rows[0]['dispatch'],rows[1]['dispatch'])
            validate=h.validate_block if name==h.VOCAB_NAME else h.reduction.validate_group
            validate(rows,[0,1],h.CONTRACTS[name])


class SinglePositions(unittest.TestCase):
    def test_same_total_does_not_prove_each_request_was_read(self):
        from tools.service_validation.paired_head import _single_positions
        rows=[dict(response=dict(usage=dict(prompt_tokens=3,completion_tokens=2))) for _ in range(2)]
        steps=[dict(selected=[0,1],requests=['x','y'],positions=[2,2],lengths=[3,3],slots=[1,0]),
               dict(selected=[0,1],requests=['y','x'],positions=[3,3],lengths=[3,3],slots=[0,1])]
        self.assertEqual(_single_positions(steps,rows),4)
        for field in ('positions','slots','lengths'):
            changed=deepcopy(steps)
            changed[1][field][0]+=1
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'HEAD_SINGLE_POSITION'):
                _single_positions(changed,rows)
        steps[1]['selected']=[1]
        steps.append(dict(selected=[0],requests=['x'],positions=[4],lengths=[3],slots=[1]))
        with self.assertRaisesRegex(ValueError,'HEAD_SINGLE_SEQUENCE'):
            _single_positions(steps,rows)
