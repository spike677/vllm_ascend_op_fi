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
            self.assertEqual(scope(),q.READERS+(q.SCALE_PREDECESSOR,))
            self.assertNotIn(q.SCALE_PREDECESSOR,q.READERS)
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


class FusedQsaReader(unittest.TestCase):
    """Describe both reviewed stacks' common widened ABI without executing any NPU op."""
    def setUp(self):
        import sys
        from fault_injection.b3 import service_qsa_input as inputs

        class Owner:
            fuse_indexer_projection = attn_output_gate = True
            main_qkv_size, index_qk_size = 8, 3
            def forward(self, positions, hidden_states):
                raise AssertionError('forward during discovery')
            def _run_qsa(self, hidden_states, positions, query, key, value, output,
                         qkv=None, gate=None, prepared_input=None, fused_projection=None, index_projection=None):
                raise AssertionError
            def _project_qkv_indexer_gate(self, projection, positions, gate_out, index_projection=None):
                raise AssertionError

        class Indexer:
            def forward(self, hidden_states, positions, out=None, *, attn, prepared_input=None,
                        main_key=None, main_value=None, main_key_cache=None, main_value_cache=None,
                        main_slot_mapping=None, main_source_row_map=None, projected_index_query=None,
                        projected_index_key=None, indexer_pcp_payload=None):
                raise AssertionError

        class Main:
            tp_size, tp_rank = 2, 1
            custom_op = bias = None
            gather_output, return_bias = False, True
            def forward(self, input_):
                raise AssertionError

        class Linear:
            def apply(self, layer, x, bias=None):
                raise AssertionError

        class W8:
            act_quant_type = torch.int8
            def apply(self, layer, x, bias=None, tp_rank=0):
                raise AssertionError

        def run(hidden_states, positions, output, gate, layer_name):
            raise AssertionError

        self.owner = owner = Owner()
        owner.indexer = Indexer()
        self.main = owner.qkv_proj = Main()
        self.main.output_partition_sizes = [4, 2, 2, 3]
        self.main.num_kv_head_replicas = 1
        owner.num_heads, owner.num_kv_heads, owner.head_dim = 1, 1, 2
        owner.indexer.index_n_heads, owner.indexer.index_head_dim = 2, 1
        owner.q_norm, owner.k_norm, owner.indexer.q_layernorm = [NS(weight=object()) for _ in range(3)]
        self.main.quant_method = Linear()
        self.main.quant_method.quant_method = W8()
        hw = NS(HardwareCapability=NS(QWEN4EXP_QSA_HOTPATH='hot'),
                get_current_hardware_profile=lambda: NS(supports=lambda key: key == 'hot'))
        hot = lambda: True
        prep = NS(can_share_qsa_quant_input=lambda hidden_states: True)
        deps = (NS(use_qsa_hotpath=hot, get_current_hardware_profile=hw.get_current_hardware_profile),
                prep, hw, NS(AscendW8A8DynamicLinearMethod=W8), NS(AscendLinearMethod=Linear), NS())
        qsa = sys.modules[__name__]
        self.enterContext(patch.multiple(qsa, create=True, AscendQwen4ExpQSAAttention=Owner,
            AscendQSAIndexer=Indexer, AscendQwen4ExpQSAQKVIndexerLinear=Main, upstream_qsa=deps[-1],
            use_qsa_hotpath=hot, can_share_qsa_quant_input=prep.can_share_qsa_quant_input,
            _qsa_shared_dynamic_quant_with_output=run))
        self.key = inputs._JOINT_OP
        def op(**kwargs):
            raise AssertionError('operator call during discovery')
        self.schema = ('vllm::' + self.key + '(Tensor projection, Tensor q_weight, Tensor k_weight, '
                       'Tensor index_q_weight, Tensor cos_sin, Tensor positions, Tensor(a!) gate_output, '
                       'int num_q_heads, int num_kv_heads, int head_size, int index_num_q_heads, '
                       'int index_head_size, float eps, float index_eps, int[] mrope_section, '
                       'int rope_dim, Tensor? index_projection=None) -> (Tensor, Tensor, Tensor, Tensor, Tensor)')
        # Use an actual registered overload. An arbitrary callable with a
        # fabricated .default does not attest the dispatcher's schema.
        lib = torch.library.Library('vllm', 'FRAGMENT')
        self.addCleanup(lib._destroy)
        lib.define(self.schema.split('::', 1)[1])
        lib.impl(self.key, op, 'PrivateUse1')
        self.ops = NS(**{self.key:getattr(torch.ops.vllm, self.key)})
        self.enterContext(patch.object(torch.ops, 'vllm', self.ops))
        runner = NS(model=NS(get_submodule={'block.self_attn':owner}.__getitem__))
        self.runner, self.reviewed = runner, (qsa, None, deps)
        self.bind = lambda source=None, rank=3, tp=(8, 3): inputs.fused_at(
            runner, self.main, 'block.self_attn', (qsa, source, deps), (8, 3), tp, rank)

    def test_joint_tp4_replicates_kv_head_ranges(self):
        tp = [0, 1, 2, 3]
        main = self.main
        main.tp_size, main.total_num_kv_heads, main.num_kv_head_replicas = 4, 2, 2
        main.weight = torch.zeros((8, 11), dtype=torch.int8)
        main.weight_scale = torch.ones(11, dtype=torch.bfloat16)
        geom = dict(hidden_size=8, num_attention_heads=4, num_key_value_heads=2, head_dim=2,
                    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=1)
        decl = dict(operator=self.key, reader='joint_qkv_indexer.1')
        cache = NS(geometry=geom, binding_groups=[dict(joint=decl)], pins={('qkv', 0):NS(methods=[main])})
        pair = dict(layer=0, path='block.self_attn.qkv_proj', widths=[8, 3])
        ops = NS(get_npu_format=lambda w: q.Q4.storage_format)
        dispatch = dict(partial_scope=True, filter=q.FILTER, readers=[dict(layer=0)],
                        geometry=dict(q=4, kv=2, dim=2, index=3, layers=[0]))
        rows = []
        for rank in tp:
            main.tp_rank = rank
            plan = self.bind(rank=rank, tp=tp)
            self.assertIs(plan.main, main)
            plan.current()
            with patch.object(q, 'review_sources', return_value=self.reviewed):
                (_, owners, _), = q.joint_layers(self.runner, dict(tp=tp, rank=rank),
                                                 cache, ops, {}, [pair])
            self.assertEqual(owners['main']['kv'], [rank // 2, rank // 2 + 1])
            self.assertEqual(owners['main']['q'], [rank, rank + 1])
            rows.append(dict(rank=rank, tp=tp, ownership=[owners], dispatch=dispatch,
                             witness=rank, ticket=rank, site='qkv', method=q.METHOD))
        q.verify_partition(rows, tp, q.METHOD)
        rows[-1]['ownership'][0]['main']['kv'] = [3, 4]
        with self.assertRaisesRegex(ValueError, 'SHARD'):
            q.verify_partition(rows, tp, q.METHOD)
        with patch.object(main, 'total_num_kv_heads', 4), self.assertRaisesRegex(ValueError, 'QSA_JOINT_PARTITION'):
            plan.current()

    def test_joint_rejects_inconsistent_replicas_and_invalid_kv_heads(self):
        self.main.tp_size = 4
        for heads, replicas in ((None, 2), (True, 4), (0, 1), (-1, 1), (3, 1), (2, 1), (2, 4)):
            self.main.total_num_kv_heads = heads
            self.main.num_kv_head_replicas = replicas
            with self.subTest(heads=heads, replicas=replicas), self.assertRaisesRegex(ValueError, 'QSA_JOINT_PARTITION'):
                self.bind(tp=[8, 3, 2, 7])

    def test_one_projection_and_joint_pin_under_local_hooks(self):
        from fault_injection.b3.quant_squeeze_v2 import SqueezeV2
        for digest in (None, '0'*64):
            plan = self.bind(digest)
            self.assertIs(plan.owner, self.owner)
            self.assertIs(plan.index, plan.main)
            self.assertTrue(plan.hot and not plan.reusable)
            self.assertEqual(plan.joint, self.owner._project_qkv_indexer_gate)
            self.assertIs(plan.operator, getattr(plan.ops, self.key))
            hook = NS(pins=[])
            for obj, name in ((plan.owner, '_project_qkv_indexer_gate'), (plan.ops, self.key),
                              (plan.main.quant_method.quant_method, 'apply')):
                SqueezeV2._bind(hook, obj, name, None)
            plan.current()
            for obj, key, _, base, owned in reversed(hook.pins):
                if owned:
                    setattr(obj, key, base)
                else:
                    delattr(obj, key)
            plan.current()
        with self.assertRaisesRegex(ValueError, 'QSA_JOINT_PARTITION'):
            self.bind(rank=8)

    def test_binding_rejects_missing_kernel_wrong_write_or_abi(self):
        op = getattr(self.ops, self.key)
        imitation = NS(default=NS(_schema=op.default._schema, has_kernel_for_dispatch_key=lambda _: True))
        with patch.object(self.ops, self.key, imitation):
            self.assertIsNone(self.bind())
        with patch.object(op.default, 'has_kernel_for_dispatch_key', return_value=False):
            self.assertIsNone(self.bind())
        for schema in (self.schema.replace('Tensor(a!) gate_output', 'Tensor gate_output'),
                       self.schema.replace('Tensor? index_projection', 'Tensor? other')):
            with patch.object(op.default, '_schema', torch._C.parse_schema(schema)):
                self.assertIsNone(self.bind())
        with patch.object(type(self.owner), '_project_qkv_indexer_gate',
                          lambda self, projection, positions, gate_out: None):
            self.assertIsNone(self.bind())
        with patch.object(self.main.quant_method.quant_method, 'act_quant_type', torch.float16):
            self.assertIsNone(self.bind())

    def test_live_replacement_and_separate_call_are_not_merged(self):
        plan = self.bind()
        for obj, key, other in (
                (self.ops, self.key, lambda **kw: None),
                (self.owner, '_project_qkv_indexer_gate', type(self.owner)()._project_qkv_indexer_gate),
                (self.owner, 'indexer', type(self.owner.indexer)()),
                (self.owner.indexer, 'index_qk_proj', self.main),
                (self.main, 'custom_op', object()),
                (self.main, 'tp_rank', 0),
                (self.main, 'num_kv_head_replicas', 2),
                (self.main, 'output_partition_sizes', [4, 2, 3, 2]),
                (self.owner.q_norm, 'weight', object()),
                (self.owner.indexer, 'index_n_heads', 1),
                (self.owner, 'fuse_indexer_projection', False)):
            with patch.object(obj, key, other, create=True), self.assertRaisesRegex(ValueError, 'QSA_JOINT_'):
                plan.current()
