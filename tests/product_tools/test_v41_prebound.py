"""Installed dedicated query protocol, using CPU tensors and actual binding classes."""
from copy import deepcopy
import asyncio
import json
import os
from pathlib import Path
import tempfile
from time import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from dcatpfi_tools.service_dedicated_worker import scope, projection_adapter
from fault_injection.b3.service_admission import deployment
from fault_injection.b3.service_projection_binding import BoundInventory
from fault_injection.b3.service_v41_links import AttentionLinks
from fault_injection.b3 import service_v41_prebound as adapted
from test_projection_manifest import release
from test_v41_production import Run, Dynamic


class Model(NS):
    __module__='vllm_ascend.worker.v1.model_runner'


class AscendW8A8DynamicLinearMethod(Dynamic):
    pass


def configured(rank,capacity=1):
    sim=Run()
    r=sim.runner=Model(**vars(sim.runner))
    cfg=r.vllm_config
    cfg.model_config.hf_text_config.model_type='deepseek_v41_text'
    cfg.model_config.hf_config=NS(model_type='deepseek_v41',architectures=['DeepseekV41ForCausalLM'])
    cfg.cache_config=NS(enable_prefix_caching=False)
    cfg.scheduler_config=NS(max_num_seqs=capacity,async_scheduling=False)
    pc=cfg.parallel_config
    pc.tensor_parallel_size,pc.enable_expert_parallel=2,True
    sim.identity.update(boot='boot'+str(rank),rank=rank,hardware='cpu',profile='v41-tp2-ep2',
                        plugin=False,measure=False,capacity=capacity,runtime=deployment(r),versions={},software={'sha256':'cpu'})
    for layer in sim.layers:
        a=layer.self_attn
        for m in ([a.wq_b,a.indexer.wq_b] if a.indexer else [a.wq_b]):
            m.quant_method.quant_method=AscendW8A8DynamicLinearMethod(sim.ops)
            m.weight=m.weight.contiguous()
    sim.ops.get_npu_format=lambda t:29
    digest,doc=release()
    ident=sim.identity
    sim.cache=BoundInventory(r,ident,ident['boot'],digest,doc['development']['v41_dummy'])
    sim.links=AttentionLinks(sim.cache,r,ident)
    sim.inv=adapted.Inventory(r,ident,sim.cache,sim.ops,names=adapted.BATCHED if capacity==8 else adapted.NAMES,links=sim.links)
    return sim


class QueryTests(unittest.TestCase):
    def test_dedicated_scope_does_not_silently_shrink_a_shared_batch(self):
        with patch.dict(os.environ,{'DCAT_DEDICATED_DP':'isolated-v41-1x2',
                                    'DCAT_DEDICATED_TASK':'v41-queries'}):
            from dcatpfi_tools.service_dedicated import PairedControl
            current=NS(producers=True,rehearsal=False,grouped=False,v41=True)
            result=asyncio.run(PairedControl.command(current,'enable',dict(target_filter={})))
            self.assertIn('EXPLICIT_QUERY_SCOPE_REQUIRED',str(result))
            self.assertIs(projection_adapter(),adapted)
            self.assertEqual(len(scope()),6)
            self.assertNotIn('b3.row10.batch_scale_crowding',scope())
            os.environ['DCAT_DEDICATED_DP']='isolated-q4-1x2'
            with self.assertRaisesRegex(ValueError,'PRODUCER_SCOPE'):
                scope()

    def test_view_authorization_recovery_and_drift(self):
        boots={'0':'boot0','1':'boot1'}
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder).resolve()/'permit.json'
            with patch.dict(os.environ,{'DCAT_SERVICE_TRIAL_FILE':str(f)}):
                sim,peer=configured(0),configured(1)
                name='b3.row31.scale_transfer_corruption'
                rows=[s.inv.discovery([name],boots)[name] for s in (sim,peer)]
                self.assertEqual([s['reason'] for s in rows],['ValueError SERVICE_READ_ONLY']*2)
                adapted.verify_group(rows,[0,1])
                for mutation in ('empty','wrong_head','reordered','replica','wrong_boot'):
                    bad=deepcopy(rows)
                    if mutation=='empty':bad.pop()
                    if mutation=='wrong_head':bad[1]['ownership'][0]['main']=[0,32]
                    if mutation=='reordered':bad.reverse()
                    if mutation=='replica':bad[1]['ownership'][1]['index']['heads']=[0,16]
                    if mutation=='wrong_boot':bad[1]['ticket']=bad[0]['ticket']
                    with self.assertRaises(ValueError,msg=mutation):
                        adapted.verify_group(bad,[0,1])
                f.write_text(json.dumps(dict(scope='isolated-development',expires=int(time())+360,
                            boots=boots,targets={name:{str(x['rank']):x['witness'] for x in rows}})))
                f.chmod(0o400)
                try:
                    with self.assertRaisesRegex(ValueError,'SERVICE_TRIAL_GROUP'):
                        sim.inv.resolve(name,dict(boots,**{'1':'other'}))
                    facts,target,adapter=sim.inv.resolve(name,boots)
                    self.assertIs(adapter,adapted.Session)
                    self.assertEqual(facts['ticket'],target.scope.ticket)
                finally:
                    f.chmod(0o600)
                    f.unlink()
                obj=adapted.ProducerBinding(sim.runner,target,sim.ops)
                stamp=dict(service='cpu',owner='test',generation=1,action='enable')
                proof=obj.step('drained',stamp,name)['unmodified']
                self.assertEqual(proof['index_sha256'],adapted.ProducerBinding(
                    peer.runner,peer.inv.targets[name],peer.ops)._weights()['index_sha256'])
                with patch.object(adapted,'stream',lambda:1):
                    obj.step('applied',stamp,name)
                    try:
                        self.assertTrue(obj.matches())
                        sim.run()
                        sim.run()
                        report=obj.snapshot()
                        self.assertEqual(report['steps'],2)
                        self.assertEqual(report['readers'],12)
                        self.assertEqual(len(report['actual_routes']),6)
                        self.assertFalse(report['unobserved'])
                    finally:
                        stop=dict(stamp,action='disable')
                        obj.step('drained',stop,name)
                        obj.step('applied',stop,name)
                self.assertEqual(obj.audit()['operands'],proof)
                sim.layers[1].self_attn.indexer.project_query=lambda:None
                with self.assertRaisesRegex(ValueError,'V41_BINDING'):
                    sim.inv.current(target.scope)
