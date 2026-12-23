"""CPU execution through real QSA and layered expert attach/detach boundaries."""
from contextlib import ExitStack
from copy import deepcopy
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import test_ep_stack_call as stack
import test_expert_slots as slots
import test_qsa_prebound as linear
from test_projection_manifest import release as bundled_release
from fault_injection.b3.service_model_manifest import service
from test_service_replicas import MockCore
from fault_injection.b3 import service_combined_scope as scope
from fault_injection.b3 import service_expert_binding as ep
from fault_injection.b3 import service_qsa_replicas as qsa
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_combined_session import CombinedSession
from fault_injection.b3.service_expert_join import GatherColumns
from fault_injection.b3.service_expert_layers import decode_layers, encode_layers
from fault_injection.b3.service_projection_binding import BoundInventory
from fault_injection.b3.service_snapshot_ownership import Owners


NAME = 'b3.row9.quant_saturation'


def release():
    """CPU operators use the same pinned release as the service under test."""
    active = service()
    if active is None:
        return bundled_release()
    # The narrow CPU rig can adjust geometry without changing the pinned document.
    return active.release.digest, deepcopy(active.package)


class Combined(unittest.TestCase):
    def build(self, engine=0, local=0, *, declared=False, fused=(), joint=False):
        ctx = self.enterContext(ExitStack())
        experts = slots.ExpertScaleReview('test_ep4_gather_tensor_receipts')
        self.addCleanup(experts.doCleanups)
        experts.setUp()
        experts.column_env()
        with patch.dict(os.environ, DCAT_SERVICE_PROFILE='q4', DCAT_DISCOVERY_RUN_ID='c'*32):
            identity = MockCore(2).worker(engine, local, 'identity', {})['identity']
        release_binding = service()
        if release_binding is not None:
            identity['model_release'] = release_binding.receipt
        view = dict(identity=[identity], sites=[dict(rank=identity['rank'],sites={})])
        (_, base, x, _), _, _ = slots.owner_fixture(2, 0, view=view, sp=False, columns=True)
        plain = linear.Prebound()
        self.addCleanup(plain.doCleanups)
        plain.setUp()
        rig, _ = plain.build(local)
        self.runner = runner = slots.NPUModelRunner(**vars(rig.runner))
        vars(runner).pop('execute_model',None)
        runner.prepare_cpu=vars(runner).pop('prepare_inputs')
        ops = rig.ops
        cfg = runner.vllm_config
        cfg.parallel_config = base.vllm_config.parallel_config
        cfg.scheduler_config = base.vllm_config.scheduler_config
        text = cfg.model_config.hf_text_config
        text.hidden_size, text.moe_intermediate_size = 2048, 4
        digest, doc = release()
        spec = doc['models']['q4']
        if declared:
            # Match the installed QKV and index geometry. Keep the CPU
            # fixture's narrow FFN and expose it in the measured dispatch.
            vars(text).update(spec['geometry'])
            ctx.enter_context(patch.dict(os.environ, DCAT_QSA_AXIS='acceptance', DCAT_EP_DETAIL='acceptance'))
            requests = ['"one"', '"two"']  # match the exact hashed bytes in stack.frame()
            if engine and getattr(self,'both_sources',False):
                requests=[f'right-{k}' for k in requests]
            slots_used = [31, 23]
            runner.req_states.req_id_to_index = dict(zip(requests, slots_used, strict=True))
            def prepare(batch):
                result = rig.prepare(batch)
                result.req_ids = requests
                if hasattr(batch,'positions'):
                    result.positions=batch.positions
                result.idx_mapping_np[:] = slots_used
                return result
            runner.prepare_cpu = prepare
            for main, side in rig.layers:
                main.total_num_heads = 2 * text.num_attention_heads
                main.total_num_kv_heads = text.num_key_value_heads
                main.head_size = text.head_dim
                size = len(identity['tp'])
                kv = text.head_dim * text.num_key_value_heads // size
                main.output_partition_sizes = [text.head_dim * main.total_num_heads // size, kv, kv]
                side.output_size = (text.indexer_n_heads + text.indexer_kv_heads) * text.indexer_head_dim
                for m, n in ((main, sum(main.output_partition_sizes)), (side, side.output_size)):
                    m.weight_scale = torch.ones(n, dtype=torch.bfloat16)
                    m.weight_scale_fp32 = m.weight_scale.float()
        else:
            spec['geometry'] = {k: getattr(text, k) for k in spec['geometry']}
        fmt = sys.modules['torch_npu'].get_npu_format
        ops.get_npu_format = lambda t: 29 if t.dtype == torch.int8 else fmt(t)
        ctx.enter_context(patch.dict(sys.modules, torch_npu=ops))
        for left, right in zip(runner.model.language_model.model.layers,
                               base.model.language_model.model.layers, strict=True):
            left.mlp = right.mlp
            left.layer_idx = right.layer_idx
            left.use_sequence_parallel = left.use_hc_sequence_parallel = False
        for main, side in rig.layers:
            for module in (main, side):
                module.weight = torch.full((text.hidden_size, module.weight_scale.numel()),
                                           1 + local if module is main else 1, dtype=torch.int8)

        # A merged fourth slice has no independent index module or second QMM.
        merged=set()
        joint_owners={}
        if joint:
            self.assertTrue(declared and fused)
            def operator(**kw):
                n=len(kw['projection'])
                d=kw['index_head_size']
                shapes=[(n,kw['num_q_heads']*kw['head_size']),(n,2,kw['num_kv_heads']*kw['head_size']),
                        (n,kw['index_num_q_heads'],d),(n,1,d),(n,d//2+3)]
                return tuple(torch.zeros(s,dtype=torch.int32 if i==4 else torch.bfloat16)
                             for i,s in enumerate(shapes))
            op_table=NS(**{qsa._JOINT_OP:operator})
            def bind(runner,main,*unused):
                owner=joint_owners.get(id(main))
                if owner is None:
                    return None
                return NS(main=main,index=main,owner=owner,joint=owner._project_qkv_indexer_gate,
                          operator=operator,ops=op_table,current=lambda:None,hot=True,reusable=False)
            ctx.enter_context(patch('fault_injection.b3.service_qsa_input.fused_at',side_effect=bind))
            ctx.enter_context(patch.object(qsa.local,'review_sources',return_value=(1,)))
            raw=ops.npu_quant_matmul
            ops.npu_quant_matmul=lambda *a,**kw: raw(*a,**kw).to(torch.bfloat16)
            self.bad_joint=None
        for i in fused:
            owner=runner.model.language_model.model.layers[i].self_attn
            main,side=owner.qkv_proj,owner.indexer.index_qk_proj
            owner.fuse_indexer_projection=True
            owner.main_qkv_size,owner.index_qk_size=main.weight.shape[1],side.weight.shape[1]
            main.weight=torch.cat((main.weight,side.weight),1)
            main.weight_scale=torch.cat((main.weight_scale,side.weight_scale))
            main.weight_scale_fp32=main.weight_scale.float()
            del owner.indexer.index_qk_proj
            merged.add(id(main))
            if joint is True or (joint and i in joint):
                joint_owners[id(main)]=owner
                main.tp_size,main.tp_rank=size,local
                main.output_partition_sizes.append(owner.index_qk_size)
                owner.num_heads=text.num_attention_heads//size
                owner.num_kv_heads=text.num_key_value_heads//size
                owner.head_dim=text.head_dim
                owner.attn_output_gate=True
                idx=owner.indexer
                idx.index_n_heads=text.indexer_n_heads
                idx.index_head_dim=text.indexer_head_dim
                owner.q_norm,owner.k_norm,idx.q_layernorm=[
                    NS(weight=torch.ones(d,dtype=torch.bfloat16))
                    for d in (owner.head_dim,owner.head_dim,idx.index_head_dim)]
                def split(projection,positions,gate_out,index_projection,*,o=owner):
                    args=dict(projection=projection,positions=positions,index_projection=index_projection,
                              gate_output=gate_out.view(len(projection),-1),q_weight=o.q_norm.weight,
                              k_weight=o.k_norm.weight,index_q_weight=o.indexer.q_layernorm.weight,
                              num_q_heads=o.num_heads,num_kv_heads=o.num_kv_heads,head_size=o.head_dim,
                              index_num_q_heads=o.indexer.index_n_heads,index_head_size=o.indexer.index_head_dim)
                    if self.bad_joint=='mutate':
                        projection.add_(1)
                    if self.bad_joint=='substitute':
                        args['projection']=projection.clone()
                    result=getattr(op_table,qsa._JOINT_OP)(**args)
                    if self.bad_joint=='discard':
                        return (*result[:2],result[2].clone(),*result[3:])
                    return result
                owner._project_qkv_indexer_gate=split

        def execute(scheduler_output, dummy_run=False, is_profile=False):
            for main, side in rig.layers:
                x = torch.ones(4, 2048, dtype=torch.bfloat16)
                x[:3, 0] = 32
                scheme = main.quant_method.quant_method
                if id(main) in joint_owners:
                    attn=joint_owners[id(main)]
                    out=scheme.apply(main,x)
                    if self.bad_joint!='missing':
                        gate=torch.zeros(len(out),attn.num_heads,attn.head_dim,dtype=out.dtype)
                        attn._project_qkv_indexer_gate(out,torch.arange(len(out)),gate,None)
                    continue
                prepared = scheme.prepare_input_for_overlap(main, x)
                scheme.apply(main, prepared)
                if id(main) not in merged:
                    side.quant_method.quant_method.apply(side, tuple(t[:3] for t in prepared))
            if not getattr(scheduler_output,'queries_only',False):
                for layer in self.fixture.layers:
                    layer.forward()

        runner.execute_cpu = execute
        runner.execute_model = self.base = runner.execute_model
        x['runtime'] = qsa.deployment(runner)
        cache = BoundInventory(runner, x, x['boot'], digest, spec)
        native=slots.reader_modules(x,base.model.language_model.model.layers[0].mlp.experts.routed_experts.moe_config.dp_group)
        with patch.dict(sys.modules,native):
            q = self.linear = qsa.Inventory(runner,x,cache,ops,names=qsa.TRANSIENT,combined=bool(fused))
        self.assertEqual(q.signature,inspect.signature(runner.execute_model))
        e = ep.Inventory(runner, x, cache, ops, names=ep.EP_ALL,
                         ep_reader=stack.stack_call.ColumnLayerSession, ep_layers=True)
        self.q = qsa.ProducerBinding(runner,q.targets[NAME],ops) if NAME in q.targets else None
        self.e = ep.GroupedBinding(runner, e.targets[NAME], ops)
        reader = NS(owner=NS(identity=x,runner=runner,rank=x['rank']), inventory=e,
                    sites={s.layer:s for s in e.layers}, column=e.layers[0].module.moe_config.dp_group)
        self.fixture = stack.Replay(reader, ctx)
        ctx.enter_context(patch.object(stack.stack_call, 'local_schedule',
                                       side_effect=lambda *args: stack.frame(self.fixture.engine, True)))
        ctx.enter_context(patch.object(torch.npu, 'current_stream', return_value=NS(npu_stream=1), create=True))
        ctx.enter_context(patch('dcatpfi_tools.service_dedicated_worker.environment', return_value=Path('.')))
        self.stamp = dict(service=x['replica']['run'], owner='owner', generation=1, action='enable')
        self.off = dict(self.stamp, action='disable')
        self.hold = dict(service=self.stamp['service'], stage='applied', action='enable',
                         operation='op', key=[self.stamp['service'], 'owner', 1, NAME])
        ctx.enter_context(patch('dcatpfi_tools.service_dedicated_gate.read_record',return_value=self.hold))
        ctx.enter_context(patch.object(e.adapter, 'page_class', return_value=stack.Pages(self.fixture.engine, True)))
        self.pair = CombinedSession(self.q,self.e,inventory=q)
        self.schedule = NS(length=3, num_scheduled_tokens={'first':2, 'second':1}, total_num_scheduled_tokens=3)
        if declared:
            self.schedule.num_scheduled_tokens = dict(zip(requests, (2,1), strict=True))

    def on(self, stage, **changes):
        return self.pair.step(stage, dict(self.stamp, **changes), NAME, operation='op')

    def stop(self):
        self.pair.step('drained', self.off, NAME, operation='off')
        return self.pair.step('applied', self.off, NAME, operation='off')

    def test_joint_reader_requires_live_operands_and_return(self):
        _,doc=release()
        layers=next(f['layers'] for f in doc['models']['q4']['families'] if f['role']=='qkv')
        for fault, reason in [('substitute','INPUTS'),('discard','RESULT'),
                              ('mutate','MODIFIED'),('missing','MISSING')]:
            with self.subTest(fault=fault):
                case=Combined()
                try:
                    case.build(declared=True,fused=layers[:1],joint=True)
                    case.bad_joint=fault
                    case.on('drained')
                    case.on('applied')
                    with self.assertRaisesRegex(ValueError,'QSA_JOINT_'+reason):
                        case.runner.execute_model(case.schedule)
                    report=case.pair.snapshot()['qsa']
                    self.assertIn('QSA_JOINT_'+reason,report['first_failure'])
                    self.assertEqual(sum(report['joint_reads'].values()),0)
                    self.assertTrue(case.stop()['bytes_verified'])
                    self.assertIs(case.runner.execute_model, case.base)
                finally:
                    case.doCleanups()

    def test_fused_drift_never_certifies_recovery(self):
        _,doc=release()
        layers=next(f['layers'] for f in doc['models']['q4']['families'] if f['role']=='qkv')
        self.build(declared=True,fused=layers)
        self.on('drained')
        self.on('applied')
        self.linear.cache.pins['qkv',layers[0]].parents[0].main_qkv_size+=1
        with self.assertRaisesRegex(ValueError,'FUSION_CHANGED'):
            self.pair.worker_status()
        with self.assertRaisesRegex(ValueError,'FUSION_CHANGED'):
            self.stop()
        self.assertTrue(self.pair.isolated)
        self.assertIsNone(self.e.live)
        self.assertIsNone(self.e.key)
        self.assertTrue(self.pair.recovery['expert']['idle_audit'])

    def test_two_real_bindings_and_restore(self):
        self.build()
        before = self.on('drained')['branches']
        self.assertIs(self.runner.execute_model, self.base)
        self.assertTrue(self.on('applied')['armed'])
        self.assertTrue(self.pair.matches())
        self.runner.execute_model(self.schedule)
        reports = self.pair.snapshot()
        self.assertGreater(reports['qsa']['attempts']['hits'], 0)
        self.assertEqual(reports['expert']['completed_steps'], 1)
        self.assertFalse(reports['expert']['first_failure'], reports['expert']['first_failure'])
        self.assertEqual(self.fixture.calls, ['W13','W2','merge'] * len(self.fixture.layers))
        end = self.stop()
        for role, result in end['branches'].items():
            self.assertEqual(result['operands'], before[role]['unmodified'])
            self.assertEqual(result['final'], reports[role])
        self.assertIs(self.runner.execute_model, self.base)
        self.assertEqual(self.pair.audit()['hooks'], 0)
        with self.assertRaisesRegex(ValueError, 'STALE'):
            self.on('drained')

    def test_second_attach_fails_after_qsa_and_unwinds_both(self):
        self.build()
        self.on('drained')
        self.fixture.dp.reduce_scatter = None  # missing late hook, after GMM and both dispatcher methods
        forward = self.fixture.layers[0].forward
        with self.assertRaisesRegex(ValueError, 'D032_BUSY'):
            self.on('applied')
        self.assertFalse(self.pair.isolated)
        self.assertIs(self.runner.execute_model, self.base)
        self.assertIs(self.fixture.layers[0].forward, forward)
        self.assertEqual(list(self.pair.recovery), ['expert', 'qsa'])
        self.assertGreater(self.pair.recovery['qsa']['final']['pins'], 0)
        self.assertFalse(self.pair.recovery['expert']['final']['pins'])
        with self.assertRaisesRegex(ValueError, 'BUSY'):
            self.on('drained', generation=2)
        self.assertTrue(self.on('rolled_back')['idle_audit'])
        with self.assertRaisesRegex(ValueError, 'ROLLBACK'):
            self.on('rolled_back')

    def test_dispatch_failure_after_both_installs(self):
        self.build()
        self.on('drained')
        self.on('applied')
        self.fixture.ctx.moe_comm_type.name = 'MC2'
        self.runner.execute_model(self.schedule)
        failed = self.pair.snapshot()
        self.assertGreater(failed['qsa']['attempts']['hits'], 0)
        self.assertIn('EP_ROUTE_BRANCH', failed['expert']['first_failure'])
        off = self.stop()
        self.assertIn('EP_ROUTE_BRANCH', off['branches']['expert']['final']['first_failure'])
        self.assertTrue(off['bytes_verified'])
        self.assertIs(self.runner.execute_model, self.base)
        self.assertFalse(self.pair.isolated)

    def test_controller_rolls_back_after_another_rank_rejects(self):
        self.build()
        self.on('drained')
        self.on('applied')
        with self.assertRaisesRegex(ValueError, 'ROLLBACK'):
            self.on('rolled_back', owner='other')
        self.assertTrue(self.pair.matches())
        self.assertTrue(self.on('rolled_back')['restored'])
        self.assertIs(self.runner.execute_model, self.base)
        self.hold['key'][2] = 2
        self.on('drained', generation=2)
        self.on('applied', generation=2)
        self.assertEqual(self.pair.generation, 2)
        self.assertTrue(self.on('rolled_back', generation=2)['idle_audit'])

    def test_operation_drift_and_wrong_service(self):
        self.build()
        with self.assertRaisesRegex(ValueError, 'OWNER'):
            self.on('drained', service='other')
        self.on('drained')
        with self.assertRaisesRegex(ValueError, 'OPERATION'):
            self.pair.step('applied', self.stamp, NAME, operation='other')
        self.assertIs(self.runner.execute_model, self.base)
        self.hold['operation'] = 'different'
        with self.assertRaisesRegex(ValueError, 'INSTALL'):
            self.on('applied')
        self.assertIs(self.runner.execute_model, self.base)
        self.assertTrue(self.on('rolled_back')['restored'])

    def test_failed_cleanup_isolates_without_skipping_other_branch(self):
        self.build()
        self.on('drained')
        self.on('applied')
        self.pair.step('drained', self.off, NAME, operation='off')
        reader = self.e.live
        reader.recovery_required = True
        with self.assertRaisesRegex(ValueError, 'EP_UNVERIFIED_INPUT'):
            self.pair.step('applied', self.off, NAME, operation='off')
        self.assertIs(self.runner.execute_model, self.base)
        self.assertTrue(self.pair.isolated and self.pair.recovery['qsa']['restored'])
        self.assertFalse(self.pair.matches())
        with self.assertRaisesRegex(ValueError, 'NOT_IDLE'):
            self.pair.audit()
        with self.assertRaisesRegex(ValueError, 'OWNER'):
            self.on('drained', generation=2)
        # Dispose of this CPU fixture only. No recovery receipt is minted.
        reader.recovery_required = False
        reader.detach()

    def test_idle_qsa_does_not_skip_remote_expert_consumption(self):
        self.build(engine=1)
        self.on('drained')
        self.on('applied')
        dummy = NS(length=1, total_num_scheduled_tokens=1, num_scheduled_tokens={'idle':1})
        self.runner.execute_model(dummy, dummy_run=True)
        reports = self.pair.snapshot()
        self.assertEqual(reports['qsa']['replica_axis']['dummy'], 1)
        self.assertEqual(reports['qsa']['readers'], 0)
        expert = reports['expert']
        self.assertIsNone(expert['first_failure'])
        self.assertEqual(len(expert['stream']), len(self.fixture.layers))
        for row in expert['stream']:
            self.assertEqual(row['local_tokens'], 0)
            self.assertGreater(row['remote_to_idle'], 0)
            self.assertEqual(row['remote_to_idle'], row['active_pairs'])
            self.assertGreater(row['changed']['w13'], 0)
        self.assertTrue(self.stop()['restored'])

    def test_runner_replaced_before_commit(self):
        self.build()
        self.on('drained')
        with patch.object(self.runner, 'execute_model', return_value=None) as other:
            with self.assertRaisesRegex(ValueError, 'ENTRY_DRIFT'):
                self.on('applied')
            self.assertIs(self.runner.execute_model, other)
            self.assertIsNone(self.e.live)
            self.assertTrue(self.on('rolled_back')['idle_audit'])

    def test_late_rollback_cannot_cross_disable_boundary(self):
        self.build()
        self.on('drained')
        self.on('applied')
        self.pair.step('drained', self.off, NAME, operation='off')
        with self.assertRaisesRegex(ValueError, 'ROLLBACK'):
            self.on('rolled_back')
        self.assertTrue(self.pair.matches())
        self.assertTrue(self.pair.step('applied', self.off, NAME, operation='off')['restored'])


def four_worker_cycle(fused=(), joint=False):
    """Serial CPU replay of four local Workers. Native groups and EP I/O are fixtures.

    Return the raw per-Worker branch receipts, including pending expert joins.
    No permission, NPU use, or concurrent engine completion is inferred here.
    """
    cycle = NS(name=NAME, identities=[], sites=[], prepared=[], reports=[], snapshots=[], final=[], clean=[])
    with patch.object(scope, 'installed', side_effect=release):
        for engine in range(2):
            for local in range(2):
                worker = Combined()
                try:
                    worker.build(engine,local,declared=True,fused=fused,joint=joint)
                    q,e=worker.linear,worker.e.target.inventory
                    x = q.identity
                    cycle.identities.append(x)
                    cycle.sites.append(scope.capture(q, e, NAME))
                    if len(cycle.sites) == 1:
                        cycle.key = worker.hold['key']
                        cycle.operation = worker.hold['operation']
                    worker.assertEqual(cycle.key, worker.hold['key'])
                    worker.assertEqual(cycle.operation, worker.hold['operation'])
                    cycle.prepared.append(worker.on('drained'))
                    worker.on('applied')
                    try:
                        if engine:
                            batch = NS(length=1, total_num_scheduled_tokens=1, num_scheduled_tokens={'idle':1})
                            worker.runner.execute_model(batch, dummy_run=True)
                        else:
                            worker.runner.execute_model(worker.schedule)
                        snapshot = worker.pair.status()
                        cycle.snapshots.append(snapshot)
                        cycle.reports.append(snapshot['branches'])
                    finally:
                        result = worker.stop()
                    cycle.clean.append(result)
                    cycle.final.append({k: v['final'] for k, v in result['branches'].items()})
                finally:
                    worker.doCleanups()
        ids = cycle.identities
        group = ids[0]['replica']
        census = dict(api_count=1, apis=[0], phase='startup', lb='internal', run=group['run'],
                      width=len(group['tp']), ep=group['ep'],
                      tp={x['replica']['engine']: x['tp'] for x in ids},
                      boots={x['rank']: x['boot'] for x in ids})
        owners = cycle.owners = Owners.bind(census, ids)
        cycle.preflight = scope.preflight(cycle.sites, owners, ids, NAME)
        cycle.columns = GatherColumns(owners, ids)
        cycle.layout = owners.expert_placement([s['expert'] for s in cycle.sites])
        dispatch = cycle.sites[0]['expert']['dispatch']
        cycle.paths, cycle.k = dispatch['paths'], dispatch['k']
        cycle.epoch = fingerprint([cycle.key, cycle.operation, cycle.layout.identity])
    return cycle


class GroupJoin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cycle = four_worker_cycle()

    def join(self, reports):
        c = self.cycle
        return stack.stack_call.stack_packets([r['expert'] for r in reports], c.layout, c.owners.members,
                    owners=c.owners, name=c.name, paths=c.paths, k=c.k, epoch=c.epoch,
                    mode='saturation', columns=c.columns)

    def test_real_receipts_join(self):
        c = self.cycle
        self.assertFalse(c.preflight['executable'] or c.preflight['qualification_granted'])
        self.assertEqual(c.reports, c.final)
        joined = self.join(c.reports)
        self.assertEqual(joined, self.join(c.final))
        for i, (r, s, x, clean) in enumerate(zip(joined, c.sites, c.identities, c.clean, strict=True)):
            self.assertEqual(c.snapshots[i], dict(rank=x['rank'], boot=x['boot'], key=c.key,
                                                  operation=c.operation, branches=c.reports[i]))
            linear_report = c.reports[i]['qsa']
            self.assertEqual(linear_report['ticket'], s['qsa']['ticket'])
            self.assertEqual(r['ticket'], s['expert']['ticket'])
            self.assertEqual(set(r['column_returns']), set(c.paths))
            self.assertGreater(r['attempts']['hits'], 0)
            self.assertTrue(clean['bytes_verified'] and clean['idle_audit'])
            self.assertTrue(all(proof['sampled']['tp_sum_words'] for proof in r['column_returns'].values()))
            if x['replica']['engine']:
                self.assertEqual(linear_report['readers'], 0)
                self.assertEqual(r['remote_to_idle'], r['active_pairs'])
            else:
                self.assertGreater(linear_report['attempts']['hits'], 0)
                call = linear_report['replica_axis']['steps'][0]
                ep_frame = decode_layers(r, x['rank'], c.paths)[0][0]['frame']
                for key in ('slots', 'counts', 'requests'):
                    self.assertEqual(call[key], ep_frame[key])
            for label, proof in clean['branches'].items():
                self.assertEqual(proof['operands'], c.prepared[i]['branches'][label]['unmodified'])

    def test_missing_member_or_bad_return(self):
        c = self.cycle
        for reports in (c.reports[:-1], c.reports[::-1], c.reports[:-1] + c.reports[:1]):
            with self.assertRaises(ValueError):
                self.join(reports)
        broken = deepcopy(c.reports)
        report = broken[0]['expert']
        rank = c.owners.members[0]
        visits = decode_layers(report, rank, c.paths)
        visits[0][0]['edges']['tp_tail']['members'].reverse()
        report.update(encode_layers(c.epoch, rank, c.paths, visits))
        with self.assertRaises(ValueError):
            self.join(broken)


class FusionScope(unittest.TestCase):
    def test_one_joint_read_per_physical_packet(self):
        from dcatpfi_tools import service_combined as bridge
        layers=next(f['layers'] for f in release()[1]['models']['q4']['families'] if f['role']=='qkv')
        for fused, name in [(layers[:1], NAME), (layers, 'b3.row11.activation_requant')]:
            with patch.object(sys.modules[__name__], 'NAME', name), patch.object(scope,'installed',side_effect=release):
                c=four_worker_cycle(fused, joint=True)
                self.assertEqual(c.reports,c.final)
                self.assertEqual([r['layer'] for r in c.preflight['scope']['qsa'] if r.get('fused')],fused)
                self.assertFalse(any(m['role']=='qsa' for m in c.preflight['missing']))
                plan=scope.service_plan(name,c.owners,c.sites)
                prepared=[dict(v,rank=x['rank'],boot=x['boot']) for v,x in zip(c.prepared,c.identities,strict=True)]
                bridge.verify_prepared(prepared,{str(s['rank']):s for s in c.sites},c.owners,name,plan=plan)
                def joined(rows):
                    return bridge.joined_status(rows,c.sites,c.owners,c.identities,
                                                key=c.key,operation=c.operation,plan=plan)
                report=joined(c.snapshots)
                self.assertEqual(sum(m['qsa_reads'] for m in report['members']),2*(2*len(layers)-len(fused)))
                self.assertEqual([sum(s['qsa']['joint_reads'].values()) for s in c.reports],
                                 [len(fused),len(fused),0,0])
                self.assertTrue(all(s['restored'] and s['idle_audit'] for s in c.clean))
                altered=deepcopy(c.snapshots)
                altered[0]['branches']['qsa']['joint_reads'].popitem()
                with self.assertRaisesRegex(ValueError,'COMBINED_JOINT_READS'):
                    joined(altered)

    def test_one_proven_one_unexposed_and_other_pairs_separate(self):
        from dcatpfi_tools import service_combined as bridge
        layers=next(f['layers'] for f in release()[1]['models']['q4']['families'] if f['role']=='qkv')
        c=four_worker_cycle(layers[:2],joint=layers[:1])
        with patch.object(scope,'installed',side_effect=release):
            self.assertEqual(c.preflight['missing'][0]['layers'],layers[1:2])
            self.assertEqual([p['layer'] for p in c.sites[0]['fused_pairs']],layers[:1])
            plan=scope.service_plan(NAME,c.owners,c.sites,profile=c.identities[0]['profile'])
            joined=bridge.joined_status(c.snapshots,c.sites,c.owners,c.identities,
                                       key=c.key,operation=c.operation,plan=plan)
            self.assertEqual(sum(m['qsa_reads'] for m in joined['members']),2*(2*len(layers)-3))
            self.assertTrue(all(r['idle_audit'] and r['restored'] for r in c.clean))
            sites=deepcopy(c.sites)
            sites[-1]['excluded_pairs'],sites[-1]['fused_pairs']=sites[-1]['fused_pairs'],sites[-1]['excluded_pairs']
            with self.assertRaisesRegex(ValueError,'COMBINED_PLAN_MEMBERS'):
                scope.service_plan(NAME,c.owners,sites,profile=c.identities[0]['profile'])

    def test_partial_and_expert_only(self):
        from dcatpfi_tools import service_combined as bridge
        _,doc=release()
        layers=next(f['layers'] for f in doc['models']['q4']['families'] if f['role']=='qkv')
        for fused in (layers[:1],layers):
            c=four_worker_cycle(fused)
            with patch.object(scope,'installed',side_effect=release):
                self.assertEqual(c.reports,c.final)
                plan=scope.service_plan(NAME,c.owners,c.sites)
                expected=('qsa','expert') if len(fused)<len(layers) else ('expert',)
                self.assertEqual(plan.roles,expected)
                self.assertEqual(c.preflight['missing'][0]['layers'],fused)
                self.assertEqual(c.preflight['missing'][0]['reason'],'FUSED_PAIR_READER_UNBOUND')
                self.assertEqual([s['layer'] for s in c.preflight['scope']['qsa']],
                                 [i for i in layers if i not in fused])
                prepared=[dict(v,rank=x['rank'],boot=x['boot']) for v,x in zip(c.prepared,c.identities,strict=True)]
                bridge.verify_prepared(prepared,{str(s['rank']):s for s in c.sites},c.owners,NAME,plan=plan)
                joined=bridge.joined_status(c.snapshots,c.sites,c.owners,c.identities,
                                            key=c.key,operation=c.operation,plan=plan)
                self.assertEqual(joined['effective_tokens'],3)
                self.assertTrue(all(r['expert_reads']>0 for r in joined['members']))
                self.assertTrue(all(r['idle_audit'] and r['restored'] for r in c.clean))
                self.assertTrue(all(set(r)==set(expected) for r in c.reports))
                self.assertEqual(sum(r['qsa_reads'] for r in joined['members']),4*(len(layers)-len(fused)))
                malformed=deepcopy(c.sites)
                for item,identity in zip(malformed,c.identities,strict=True):
                    left,right=item['excluded_pairs'][0]['widths']
                    item['excluded_pairs'][0]['widths']=[left-1,right+1]
                    item['binding']=scope._proof(item,identity)
                with self.assertRaisesRegex(ValueError,'COMBINED_EXCLUSION_WIDTHS'):
                    scope.preflight(malformed,c.owners,c.identities,NAME)
                if len(fused)==len(layers):
                    empty=deepcopy(c.sites)
                    for item in empty:
                        del item['expert']
                    with self.assertRaises((KeyError,ValueError)):
                        scope.service_plan(NAME,c.owners,empty)
                stale=deepcopy(c.sites)
                stale[-1]['excluded_pairs'].pop()
                stale[-1]['binding']=scope._proof(stale[-1],c.identities[-1],plan.roles)
                with self.assertRaises(ValueError):
                    scope.preflight(stale,c.owners,c.identities,NAME)
                with self.assertRaises(ValueError):
                    scope.service_plan(NAME,c.owners,stale)
                bad=deepcopy(c.snapshots)
                bad[-1]['branches'].pop('expert')
                with self.assertRaises(ValueError):
                    bridge.joined_status(bad,c.sites,c.owners,c.identities,key=c.key,operation=c.operation)
