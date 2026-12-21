"""Real service transitions over the installed adapter with small CPU projections."""
from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3 import service_qsa_prebound as q
from fault_injection.b3.service_projection_binding import BoundInventory
from test_projection_producer_session import Fixture,Scheme
from test_projection_manifest import release


class Runner(NS):
    __module__='vllm_ascend.worker.v2.model_runner'


class Prebound(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.file=Path(stack.enter_context(TemporaryDirectory())).resolve()/'grant'
        stack.enter_context(patch.dict(os.environ,DCAT_SERVICE_TRIAL_FILE=str(self.file)))
        stack.enter_context(patch('fault_injection.b3.service_qsa_production._stream',return_value=2))
        stack.enter_context(patch.object(q,'review_sources',return_value=()))
        def pair(runner,main,path,reviewed):
            owner=runner.model.get_submodule(path)
            return NS(owner=owner,main=main,index=owner.indexer.index_qk_proj,hot=False,
                      current=lambda:None,reusable=True,source=None)
        stack.enter_context(patch.object(q,'readers_at',side_effect=pair))
        self.boots={'0':'first','1':'second'}

    def build(self,rank,names=q.NAMES):
        rig=Fixture(False)
        rig.runner=runner=Runner(**vars(rig.runner))
        runner.batch_sharder=None
        cfg=runner.vllm_config
        text=cfg.model_config.hf_text_config
        text.model_type='qwen4_moe_text'
        text.num_attention_heads=2
        text.head_dim=text.indexer_n_heads=text.indexer_head_dim=text.indexer_kv_heads=1
        text.hidden_size=2
        cfg.model_config.enforce_eager=True
        cfg.model_config.hf_config=NS(model_type='qwen4_moe',architectures=['Qwen4MoeForConditionalGeneration'])
        cfg.cache_config=NS(enable_prefix_caching=True)
        cfg.scheduler_config=NS(async_scheduling=True,max_num_seqs=8)
        cfg.kv_transfer_config=cfg.speculative_config=cfg.lora_config=None
        cfg.parallel_config=NS(tensor_parallel_size=2,enable_expert_parallel=False,
                               data_parallel_size=1,pipeline_parallel_size=1)
        rig.ops.get_npu_format=lambda w:29
        rig.layers=[]
        for i,kind in enumerate(text.layer_types):
            if kind!='full_attention':
                continue
            owner=runner.model.language_model.model.layers[i].self_attn
            main,side=owner.qkv_proj,owner.indexer.index_qk_proj
            owner.attn_output_gate=True
            main.total_num_heads=4
            main.total_num_kv_heads=2
            main.head_size=1
            main.output_partition_sizes=[2,1,1]
            side.output_size=2
            for module in (main,side):
                module.quant_method.quant_method=Scheme(rig.ops)
            rig.layers.append((main,side))
        digest,doc=release()
        spec=doc['models']['q4']
        spec['geometry']={k:getattr(text,k) for k in spec['geometry']}
        ident=dict(boot=self.boots[str(rank)],rank=rank,tp=[0,1],ep=None,profile='q4-tp2',plugin=False,
                   measure=False,versions={},hardware='cpu',software={'sha256':'test'},
                   runtime=q.deployment(runner))
        cache=BoundInventory(runner,ident,ident['boot'],digest,spec)
        inv=q.Inventory(runner,ident,cache,rig.ops,names=names)
        return rig,inv

    def test_upstream_fingerprint_is_diagnostic_for_producers(self):
        import sys
        from fault_injection.b3 import service_qsa_input as inputs
        from fault_injection.b3.source_contracts import describe_source
        entries=('Site.forward',)
        base=b'class Site:\n    def forward(self, x): return x\n'
        modules={key:NS() for key in (inputs.QSA,*inputs.SOURCES)}
        with patch.dict(sys.modules,modules), TemporaryDirectory() as directory:
            path=Path(directory)/'qsa.py'
            modules[inputs.QSA].__file__=str(path)
            hashes=set()
            for raw in (base,base+b'# comment\n',base+b'    def unrelated(self): pass\n',None):
                if raw is None:
                    del modules[inputs.QSA].__file__
                else:
                    path.write_bytes(raw)
                evidence={}
                _,digest,_=inputs.review_sources(evidence)
                hashes.add(digest)
                self.assertIn(inputs.QSA,evidence['unverified'])
                self.assertEqual(evidence['measured'][inputs.QSA],digest)
            self.assertEqual(len(hashes),4)
            # Development hints are not an execution selector.
            self.assertEqual(describe_source(base,entries),describe_source(base+b'# comment\n',entries))
            self.assertNotEqual(describe_source(base,entries),
                                describe_source(base+b'    def unrelated(self): pass\n',entries))
            del sys.modules[inputs.QSA]
            with self.assertRaisesRegex(ValueError,'QSA_DEPENDENCY_MISSING'):
                inputs.review_sources({})

    def test_pinned_reader_does_not_infer_entry_from_source(self):
        from fault_injection.b3 import service_qsa_input as inputs
        rig,_=self.build(0)
        main,side=rig.layers[0]
        class Layer:
            def forward(self):
                raise AssertionError('discovery must not invoke the model')
        owner=Layer()
        owner.qkv_proj=main
        owner.fuse_indexer_projection=False
        owner.indexer=Layer()
        owner.indexer.index_qk_proj=side
        hot=lambda:False
        qsa=NS(use_qsa_hotpath=hot,can_reuse_qsa_dynamic_quant=lambda *_:True,
               prepare_qsa_dynamic_quant=lambda:None,can_share_qsa_quant_input=lambda:True)
        for source in (None,'f'*64,*inputs.PATHS):
            plan=inputs.Readers(owner,main,side,qsa,hot,False,True,source,inputs._binding(owner,qsa))
            plan.current()
            self.assertFalse(plan.describe()['entry_observed'])
            self.assertNotIn('branch',plan.describe())
            with patch.object(owner,'forward',lambda:None),self.assertRaisesRegex(ValueError,'QSA_ENTRY_CHANGED'):
                plan.current()
            # Same function, wrong receiver. No source or tensor changed.
            for obj in (owner,owner.indexer):
                with patch.object(obj,'forward',Layer().forward),self.assertRaisesRegex(ValueError,'QSA_ENTRY_CHANGED'):
                    plan.current()
            with patch.object(owner,'fuse_indexer_projection',True),self.assertRaisesRegex(ValueError,'FUSED_INDEX'):
                plan.current()

    def test_pinned_qsa_keeps_real_parents_for_both_dynamic_routes(self):
        rig,inv=self.build(0)
        name=next(k for k in q.NAMES if q.CONTRACTS[k].mode=='saturation')
        target=inv.targets[name]
        live=q.Session(rig.runner,target,rig.ops,q.RECIPES[name],measure=False)
        original=rig.runner.model.language_model.model.layers[3]
        owner=original.self_attn
        changed=torch.nn.Module()
        changed.indexer=owner.indexer
        changed.qkv_proj=owner.qkv_proj
        changed.fuse_indexer_projection=False
        side=torch.nn.Module()
        side.index_qk_proj=owner.indexer.index_qk_proj
        # Both leaf objects, layouts and methods remain identical. Startup
        # resolution and the active pre-forward check must reject a stale parent.
        for module,key,replacement in ((original,'self_attn',changed),(owner,'indexer',side)):
            with self.subTest(key=key),patch.object(module,key,replacement):
                with self.assertRaisesRegex(ValueError,'QSA_OWNER_CHANGED'):
                    inv.current(target.scope)
                with self.assertRaisesRegex(ValueError,'QSA_OWNER_CHANGED'):
                    live.dispatch.check_targets()
            inv.current(target.scope)
            live.dispatch.check_targets()

    def test_producer_methods_and_operators(self):
        rig,inv=self.build(0)
        target=inv.targets[next(k for k in q.NAMES if q.CONTRACTS[k].mode=='saturation')]
        scheme=rig.layers[0][1].quant_method.quant_method
        for method in ('prepare_input_for_overlap','apply'):
            with patch.object(scheme,method,lambda x,layer:None):
                with self.assertRaisesRegex(ValueError,'QSA_CALL_'):
                    q.producer_methods(inv.layers,inv.cache.producer_binding['framework'])
                with self.assertRaisesRegex(ValueError,'QSA_PRODUCER_CHANGED'):
                    inv.check_entry(target.scope)
        for op in ('npu_quant_matmul','npu_dynamic_quant'):
            with patch.object(rig.ops,op,None),self.assertRaisesRegex(ValueError,'QSA_OPERATOR_'+op):
                inv.check_entry(target.scope)

    def test_producer_selection_reused_only_within_binding(self):
        with patch.object(q,'selection',wraps=q.selection) as choose:
            for rank in range(2):
                _,inv=self.build(rank,names=q.NAMES+q.READERS)
                scopes=[inv.targets[name].scope for name in q.NAMES]
                self.assertEqual(len({s.ticket for s in scopes}),len(q.NAMES))
                for scope in scopes:
                    with self.subTest(rank=rank,name=scope.name):
                        direct=q.selection(inv.cache,inv.runner,inv.identity,inv.epoch,
                                           scope.name,**q.FILTER)
                        self.assertEqual(scope,direct)
                        self.assertEqual(scope.ticket,direct.ticket)
                        self.assertIs(scope.physical,scopes[0].physical)
                        with self.assertRaisesRegex(ValueError,'ROLE'):
                            scope.for_producer(q.READERS[0])
            self.assertEqual(choose.call_count,2*(1+len(q.READERS)+len(q.NAMES)))

    def test_single_group_scope_and_authorization(self):
        pairs=[self.build(i) for i in range(2)]
        with patch('fault_injection.b3.service_reload_evidence.bytes_of',
                   side_effect=AssertionError('unexpected weight transfer')):
            discovery=[inv.discovery(q.NAMES,self.boots) for _,inv in pairs]
        targets={}
        for name in q.NAMES:
            both=[d[name] for d in discovery]
            q.verify_group(both,[0,1])
            self.assertEqual(len(both[0]['ownership']),10)
            self.assertTrue(all(row['reason']=='ValueError SERVICE_READ_ONLY' for row in both))
            targets[name]={str(i):row['witness'] for i,row in enumerate(both)}
            for issue in ('swap','missing','duplicate','shard','scope'):
                rows=deepcopy(both)
                if issue=='swap':
                    rows.reverse()
                if issue=='missing':
                    rows.pop()
                if issue=='duplicate':
                    rows[1]=rows[0]
                if issue=='shard':
                    rows[0]['ownership'][0]['main']['kv']=[1,2]
                if issue=='scope':
                    rows[1]['dispatch']['readers'].pop()
                with self.assertRaises(ValueError):
                    q.verify_group(rows,[0,1])
        self.file.write_text(json.dumps(dict(scope='isolated-development',boots=self.boots,
                            targets=targets,expires=int(time.time())+120)))
        self.file.chmod(0o400)
        self.addCleanup(self.file.chmod,0o600)
        for rig,inv in pairs:
            for name in q.NAMES:
                facts,target,adapter=inv.resolve(name,self.boots)
                self.assertIs(target,inv.targets[name])
                self.assertIs(adapter,q.Session)
                self.assertEqual(facts['witness'],target.facts['witness'])
            with self.assertRaisesRegex(ValueError,'TRIAL_TARGET'):
                self.build(inv.identity['rank'])[1].resolve(name,self.boots)

    def test_read_edge_protocol_has_its_own_grants_and_never_rescans(self):
        rigs=[self.build(rank,q.READERS) for rank in (0,1)]
        with patch.object(q,'selection',side_effect=AssertionError('unplanned selection')):
            for name in q.READERS:
                rows=[inv.discovery([name],self.boots)[name] for rig,inv in rigs]
                q.verify_group(rows,[0,1])
                self.assertTrue(all(x['reason']=='ValueError SERVICE_READ_ONLY' for x in rows))
                for rig,inv in rigs:
                    binding=q.ProducerBinding(rig.runner,inv.targets[name],rig.ops)
                    stamp=dict(service='q',owner='tester',generation=2,action='enable')
                    binding.step('drained',stamp,name)
                    binding.step('applied',stamp,name)
                    rig.run(5)
                    status=binding.snapshot()
                    self.assertEqual(status['events']['intact_pairs'],20)
                    self.assertFalse(status['recovery_required'])
                    stamp['action']='disable'
                    binding.step('drained',stamp,name)
                    self.assertTrue(binding.step('applied',stamp,name)['bytes_verified'])
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='qsa-readers',
                        DCAT_DEDICATED_DP='isolated-q4-1x2'):
            from dcatpfi_tools.service_dedicated_worker import scope
            self.assertEqual(scope(),q.READERS)
            self.assertFalse(set(scope()) & set(q.NAMES))

    def test_lifecycle_each_name(self):
        rig,inv=self.build(1)
        for i,name in enumerate(q.NAMES):
            target=inv.targets[name]
            b=q.ProducerBinding(rig.runner,target,rig.ops)
            stamp=dict(service='q',owner='tester',generation=i+1,action='enable')
            result=b.step('drained',stamp,name)
            self.assertEqual(result['unmodified']['count'],60)
            b.step('applied',stamp,name)
            self.assertTrue(b.matches())
            for n in (3,5):
                rig.run(n)
            status=b.snapshot()
            self.assertEqual(status['events']['closed_producers'],20)
            self.assertEqual(status['readers'],40)
            self.assertEqual(len(status['physical_reads']),20)
            self.assertEqual(status['unobserved'],[])
            stamp['action']='disable'
            b.step('drained',stamp,name)
            cleared=b.step('applied',stamp,name)
            self.assertTrue(cleared['bytes_verified'] and cleared['idle_audit'])
            self.assertEqual(cleared['operands'],result['unmodified'])
            self.assertEqual(b.snapshot(),dict(idle=True,pins=0))
            self.assertFalse(b.key)
            self.assertIsNotNone(rig.run(4))

    def test_rollback_on_install_failure_and_foreign_owner(self):
        rig,inv=self.build(0)
        name=q.NAMES[0]
        b=q.ProducerBinding(rig.runner,inv.targets[name],rig.ops)
        stamp=dict(service='q',owner='tester',generation=1,action='enable')
        b.step('drained',stamp,name)
        old=rig.ops.npu_dynamic_quant
        rig.layers[-1][1].quant_method.quant_method.prepare_input_for_overlap=None
        with self.assertRaisesRegex(ValueError,'D032_BUSY'):
            b.step('applied',stamp,name)
        self.assertIs(rig.ops.npu_dynamic_quant,old)
        with self.assertRaisesRegex(ValueError,'D032_OWNER'):
            b.step('rolled_back',dict(stamp,owner='other'),name)
        self.assertTrue(b.step('rolled_back',stamp,name)['restored'])

    def test_b1_then_two_batch_groups(self):
        import numpy as np
        rig,inv=self.build(0)
        name=next(n for n in q.NAMES if q.RECIPES[n].mode=='shared_int8')
        b=q.ProducerBinding(rig.runner,inv.targets[name],rig.ops)
        stamp=dict(service='q',owner='tester',generation=1,action='enable')
        b.step('drained',stamp,name)
        original=rig.runner.prepare_inputs
        def prepare(batch):
            if len(batch.num_scheduled_tokens)>1:
                return original(batch)
            n=batch.length
            return NS(req_ids=['first'],idx_mapping_np=np.array([0]),num_reqs=1,
                      num_tokens=n,num_draft_tokens=0,num_scheduled_tokens=np.array([n]),
                      query_start_loc_np=np.array([0,n]))
        rig.runner.prepare_inputs=prepare
        b.step('applied',stamp,name)
        rig.runner.execute_model(NS(length=3,num_scheduled_tokens={'first':3}))
        first=b.snapshot()
        self.assertEqual(first['producer_members'],{1:10})
        self.assertEqual(first['events']['NOT_CO_SCHEDULED'],10)
        self.assertEqual(first['attempts']['hits'],0)
        for n in (3,5):
            rig.run(n)
        last=b.snapshot()
        self.assertEqual(last['producer_members'],{1:10,2:20})
        self.assertEqual(last['attempts']['hits'],40)
        self.assertEqual(last['changed_rows'],last['multi_changed_rows'])
        self.assertEqual(set(last['multi_reads'].values()),{2})
        self.assertEqual(set(last['physical_reads'].values()),{3})
        cleared=b.step('applied',dict(stamp,action='disable'),name)
        self.assertTrue(cleared['idle_audit'] and cleared['bytes_verified'])

    def test_unselected_command_cannot_fall_back_to_one_layer(self):
        import asyncio
        from dcatpfi_tools.service_dedicated import PairedControl
        c=NS(producers=True,rehearsal=False)
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='qsa-production'):
            for fields in ({},{'module_glob':'*'},dict(q.FILTER,layers='3')):
                r=asyncio.run(PairedControl.command(c,'enable',dict(target_filter=fields)))
                self.assertEqual(r['code'],'EXPLICIT_QSA_SCOPE_REQUIRED')
                self.assertTrue(r['state_unchanged'])

    def test_no_second_reader_from_a_stale_generation(self):
        rig,inv=self.build(0)
        target=inv.targets[q.NAMES[0]]
        inv.cache.invalidate()
        with self.assertRaises(ValueError):
            inv.current(target.scope)
