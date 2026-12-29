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
        self.owners = Owners('q', ((0,), (1,)), (0, 1), ('first','second'), (0,1), (0,0))

    def make(self, rank, names=replica.TRANSIENT, *, weight_layers=None, different=None, capacity=8, requests=None):
        width=len(self.owners.tp[0])
        ordinal=self.owners.members.index(rank)
        engine,shard=divmod(ordinal,width)
        rig, _ = self.rig.build(shard)
        runner = rig.runner
        original = runner.execute_model

        def execute(scheduler_output, intermediate_tensors=None, dummy_run=False, *,
                    is_profile=False):
            if scheduler_output.total_num_scheduled_tokens:
                return original(scheduler_output)
        runner.execute_model = execute
        cfg = runner.vllm_config
        cfg.scheduler_config.max_num_seqs=capacity
        if requests is not None:
            ids=list(requests)
            slots=[capacity-2,capacity-1]
            runner.req_states.req_id_to_index=dict(zip(ids,slots,strict=True))
            base=runner.prepare_inputs
            def prepare(batch):
                result=base(batch)
                result.req_ids=ids
                result.idx_mapping_np[:]=slots
                return result
            runner.prepare_inputs=prepare
        cfg.parallel_config = NS(tensor_parallel_size=width, data_parallel_size=2,
                                 enable_expert_parallel=True, pipeline_parallel_size=1)
        text = cfg.model_config.hf_text_config
        text.num_attention_heads = text.num_key_value_heads = width
        for main, side in rig.layers:
            main.total_num_heads = 2*width
            main.total_num_kv_heads = width
            if width>1:
                # Different main tensors and scales per TP column. One common index.
                main.weight.fill_(1+shard)
                main.weight_scale.fill_(1+shard)
                main.weight_scale_fp32.copy_(main.weight_scale.float())
        if different:
            # A valid, independently pinned worker loaded different bytes before
            # startup. Mutations after binding are rejected by pin.check_live.
            rig.layers[1][int(different=='qsa_index')].weight[0,0].add_(1)
        digest, doc = release()
        spec = doc['models']['q4']
        spec['geometry'] = {k:getattr(text,k) for k in spec['geometry']}
        g = dict(run=self.owners.service, world=sorted(self.owners.members),
                 dp=[group[shard] for group in self.owners.tp], ep=list(self.owners.ep), worker_rank=shard,
                 tp=list(self.owners.tp[engine]), engine=engine, rank=rank, profile='q4')
        env = dict(boot=self.owners.boots[ordinal], rank=rank, tp=g['tp'], ep=g['ep'], profile='q4',
                   replica=g, plugin=False, measure=False, versions={}, hardware='cpu',
                   software={'sha256':'test'}, runtime=replica.deployment(runner))
        cache = BoundInventory(runner, env, env['boot'], digest, spec)
        def bind(runner,*,evidence):
            # A runner-only fingerprint change does not make the QSA readers unreviewed.
            module=replica.RUNNERS[0][0]
            evidence.update(measured={module:None},unverified=[module])
            return inspect.signature(execute)
        with patch.object(replica,'runner_signature',side_effect=bind):
            inv = replica.Inventory(runner, env, cache, rig.ops, names=names,weight_layers=weight_layers)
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

    def test_runner_signature_without_source(self):
        import sys
        from types import ModuleType
        # Real method binding, no import of vLLM and no execution of either runner.
        modules={}
        base=object
        for module,cls,_ in reversed(replica.RUNNERS):
            parent,leaf=module.rsplit('.',1)
            modules[parent]=ModuleType(parent)
            obj=modules[module]=ModuleType(module)
            setattr(modules[parent],leaf,obj)
            def execute(self,scheduler_output,dummy_run=False,*,is_profile=False):
                raise AssertionError('binding invoked the runner')
            execute.__module__=module
            base=type(cls,(base,),dict(execute_model=execute,prepare_inputs=lambda self,scheduler_output:None))
            setattr(obj,cls,base)
        with patch.dict(sys.modules,modules):
            runner=base()
            evidence={}
            self.assertEqual(replica.runner_signature(runner,evidence=evidence),
                             inspect.signature(runner.execute_model))
            self.assertEqual(set(evidence['unverified']),{r[0] for r in replica.RUNNERS})
            self.assertEqual(replica.runner_signature(runner),inspect.signature(runner.execute_model))
            # A comment-only patch must only change the recorded provenance.
            import tempfile
            from pathlib import Path
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'model_runner.py'
                module=replica.RUNNERS[0][0]
                modules[module].__file__=str(path)
                seen=[]
                for data in (b'pass',b'pass  # patch'):
                    path.write_bytes(data)
                    facts={}
                    self.assertEqual(replica.runner_signature(runner,evidence=facts),
                                     inspect.signature(runner.execute_model))
                    seen.append(facts['measured'][module])
                    self.assertIn(module,facts['unverified'])
                self.assertNotEqual(*seen)
            with patch.object(runner,'execute_model',base().execute_model), \
                    self.assertRaisesRegex(ValueError,'QSA_REPLICA_SCHEDULE'):
                replica.runner_signature(runner)
            with patch.object(base,'prepare_inputs',lambda self,*,scheduler_output:None), \
                    self.assertRaisesRegex(ValueError,'QSA_REPLICA_SCHEDULE'):
                replica.runner_signature(runner)
            def reordered(self,metadata,scheduler_output,dummy_run=False,is_profile=False):
                raise AssertionError('never invoked')
            reordered.__module__=module
            with patch.object(base,'execute_model',reordered), \
                    self.assertRaisesRegex(ValueError,'QSA_REPLICA_SCHEDULE'):
                replica.runner_signature(runner)
            with patch.object(base.execute_model,'__kwdefaults__',{'is_profile':True}), \
                    self.assertRaisesRegex(ValueError,'QSA_REPLICA_DUMMY'):
                replica.runner_signature(runner,evidence={})
            with patch.object(base,'prepare_inputs',None), \
                    self.assertRaisesRegex(ValueError,'QSA_REPLICA_SCHEDULE'):
                replica.runner_signature(runner,evidence={})

    def test_runner_drift_does_not_reject_separately_reviewed_consumers(self):
        rig,inventory=self.make(self.owners.members[0])
        for name in replica.local.READERS:
            target=inventory.targets[name]
            self.assertIn(replica.RUNNERS[0][0],target.facts['upstream']['unverified'])
            inventory.check_entry(target.scope)
            with patch.object(rig.runner,'prepare_inputs',lambda *a:None), \
                    self.assertRaisesRegex(ValueError,'QSA_REPLICA_CHANGED'):
                inventory.resolve(name,self.rig.boots)
            with patch.object(inventory,'reader_review_pending',True), \
                    self.assertRaisesRegex(ValueError,'QSA_READER_REVIEW_REQUIRED'):
                inventory.check_entry(target.scope)

    def test_fingerprint_independent_of_member_closure(self):
        pairs=[self.make(i) for i in self.owners.members]
        env=[inv.identity for _,inv in pairs]
        for name in replica.local.NAMES:
            with self.subTest(name=name):
                sites=[inv.discovery([name],self.rig.boots)[name] for _,inv in pairs]
                proof=replica.verify_sites(sites,self.owners,env,name)
                for value in (None,'b'*64):
                    changed=deepcopy(sites)
                    changed[-1]['upstream']={'measured':{'qsa':value},'unverified':['qsa']}
                    self.assertEqual(proof,replica.verify_sites(changed,self.owners,env,name))
                    self.assertTrue(all('permit' not in x for x in changed))
                changed[-1]['dispatch']['readers'][0]['index']='other_reader'
                with self.assertRaisesRegex(ValueError,'QSA_REPLICA_SELECTION'):
                    replica.verify_sites(changed,self.owners,env,name)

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

    def fused_binding(self,rank,name,*,malformed=None):
        """Use the real pinned closure and selection, without installing a live reader."""
        import torch
        from test_projection_manifest import model_fixture
        runner,ident,digest,spec=model_fixture('q4',fused=True)
        tp=next(g for g in self.owners.tp if rank in g)
        epoch=self.owners.boots[self.owners.members.index(rank)]
        ident.update(rank=rank,tp=list(tp),ep=list(self.owners.ep),boot=epoch)
        cfg=runner.vllm_config.model_config.hf_text_config
        cfg.hidden_size=cfg.num_attention_heads=cfg.num_key_value_heads=2
        cfg.head_dim=cfg.indexer_n_heads=cfg.indexer_head_dim=cfg.indexer_kv_heads=1
        spec['geometry']={k:getattr(cfg,k) for k in spec['geometry']}
        for layer in runner.model.language_model.model.layers:
            if not getattr(layer.self_attn,'fuse_indexer_projection',False):
                continue
            mod=layer.self_attn.qkv_proj
            mod.weight[:,:4].fill_(1+tp.index(rank))
            mod.weight_scale[:4].fill_(1+tp.index(rank))
            mod.weight_scale_fp32=mod.weight_scale.float()
            mod.weight_offset=torch.zeros_like(mod.weight_scale)
            if malformed:
                malformed(mod)
        q=replica.local
        cache=BoundInventory(runner,ident,epoch,digest,spec)
        pairs=q.fused_exclusions(cache)
        scope=q.selection(cache,runner,ident,epoch,name,**q.FILTER)
        inv=NS(cache=cache,site='qsa',runner=runner,identity=ident,targets={},fusions=pairs,
               current=lambda _:cache.view(runner,ident,epoch))
        target=inv.targets[name]=q.Target(inv,scope,dict(dispatch=dict(fused_pairs=pairs)))
        return replica.ProducerBinding(runner,target,NS())

    def test_fused_copy_domains_and_audit(self):
        import torch
        group=self.owners=Owners('q',((7,2),(5,1)),(5,2,1,7),('a','b','c','d'))
        with torch.inference_mode():
            for name in ('b3.row9.quant_saturation','b3.row11.activation_requant'):
                bindings=[self.fused_binding(rank,name) for rank in group.members]
                def records():
                    return [dict(rank=r,boot=boot,unmodified=b._weights())
                            for r,boot,b in zip(group.members,group.boots,bindings,strict=True)]
                good=records()
                replica.verify_copies(good,group)
                before=good[0]['unmodified']
                self.assertNotEqual(before['sha256'],good[1]['unmodified']['sha256'])
                count=len(bindings[0].target.scope.physical)
                self.assertEqual((before['count'],before['bytes']),(4*count,(12+12+12+24)*count))
                def first(b):
                    inv=b.target.inventory
                    return inv.cache.pins['qkv',inv.fusions[0]['layer']].methods[0]
                # Both DP copies of one TP column drift together, leaving DP equality intact.
                for label in ('weight','weight_scale','weight_scale_fp32','weight_offset'):
                    tails=[getattr(first(b),label)[...,4] for b in bindings[::2]]
                    for t in tails:
                        t.add_(1)
                    changed=records()
                    self.assertEqual(changed[0]['unmodified'],changed[2]['unmodified'])
                    with self.subTest(label=label),self.assertRaisesRegex(ValueError,'REPLICA_CONTENT'):
                        replica.verify_copies(changed,group)
                    for t in tails:
                        t.sub_(1)
                bindings[0]._before=before
                weight=first(bindings[0]).weight
                weight[0,0].add_(1)
                changed=records()
                self.assertEqual(changed[0]['unmodified']['index_sha256'],before['index_sha256'])
                with self.assertRaisesRegex(ValueError,'REPLICA_CONTENT'):
                    replica.verify_copies(changed,group)
                with self.assertRaisesRegex(ValueError,'QSA_OPERAND_CHANGE'):
                    bindings[0].audit()
                weight[0,0].sub_(1)
                self.assertEqual(bindings[0].audit()['operands'],before)
                self.assertEqual(records(),good)

    def test_fused_index_converts_before_slicing(self):
        """Simulate a different storage order on CPU, without modeling the native NZ format."""
        import torch
        from fault_injection.b3.service_reload_evidence import bytes_of
        class Simulated(torch.Tensor):
            @property
            def device(self):
                return NS(type='npu')
            def cpu(self):
                return self.as_subclass(torch.Tensor)
        logical=torch.arange(12,dtype=torch.int8).reshape(2,6)
        raw=logical.T.contiguous().reshape(2,6).as_subclass(Simulated)
        def convert(t,fmt):
            self.assertIs(t,raw)
            self.assertEqual(fmt,2)
            return t.reshape(6,2).T.contiguous()
        ops=NS(get_npu_format=lambda t:29 if t is raw else 2,npu_format_cast=convert)
        read=replica.ProducerBinding._index_copy
        expected=bytes_of(logical[:,4:])
        self.assertNotEqual(expected,bytes_of(raw.cpu()[:,4:]))
        self.assertEqual(read(NS(ops=ops),'weight',raw,4),expected)
        ops.npu_format_cast=lambda t,fmt:t.view_as(t)
        with self.assertRaisesRegex(ValueError,'READBACK_CAST'):
            read(NS(ops=ops),'weight',raw,4)

    def test_fused_readback_rejects_unproved_scope_and_layout(self):
        from fault_injection.b3.service_snapshot_budget import OBJECT
        self.owners=Owners('q',((7,2),(5,1)),(5,2,1,7),('a','b','c','d'))
        name='b3.row9.quant_saturation'
        binding=self.fused_binding(7,name)
        with self.assertRaisesRegex(ValueError,'FUSED_READBACK_SCOPE'):
            binding._weights({})
        with self.assertRaisesRegex(ValueError,'FUSED_READBACK_SCOPE'):
            self.fused_binding(7,'b3.row10.scale_overestimate')._weights()
        with patch.dict(OBJECT,weight=11),self.assertRaisesRegex(ValueError,'READBACK_BUDGET'):
            binding._weights()
        with patch.dict(binding.target.facts,dispatch={}),self.assertRaisesRegex(ValueError,'READBACK_SCOPE'):
            binding._weights()
        for value,reason in ((lambda m:m.weight_scale,'ALIAS'),
                             (lambda m:m.weight_scale.float(),'LAYOUT')):
            bad=self.fused_binding(7,name,malformed=lambda m:setattr(m,'weight_offset',value(m)))
            with self.assertRaisesRegex(ValueError,'FUSED_READBACK_'+reason):
                bad._weights()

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


    def test_qsa_prefix_axis_and_bounded_attribution(self):
        import json
        import torch
        from fault_injection.b3 import service_qsa_production as producer
        from tools.service_validation.replica_projection_review import check_axis
        rig,inv=self.make(1)
        name='b3.row9.quant_saturation'
        target=inv.targets[name]
        def execute(detail):
            with patch.dict(os.environ,DCAT_QSA_AXIS=detail):
                session=replica.Session(rig.runner,target,rig.ops,replica.local.RECIPES[name],measure=False)
            session.attach()
            try:
                with patch.object(producer,'local_spans',wraps=producer.local_spans) as parse:
                    out=rig.runner.execute_model(NS(length=3,num_scheduled_tokens={'first':2,'second':1},
                                                  total_num_scheduled_tokens=3))
                    self.assertEqual([c.args[-1] for c in parse.call_args_list],[3,4])
                    self.assertFalse(session._axes)
                    first=json.loads(json.dumps(session.report()))
                    for length in (3,5):
                        rig.runner.execute_model(NS(length=length,
                            num_scheduled_tokens={'first':length-1,'second':1},total_num_scheduled_tokens=length))
                    self.assertEqual([c.args[-1] for c in parse.call_args_list],[3,4,3,4,5,6])
                return out,first,session.report()
            finally:
                session.detach()
                self.assertTrue(session.report()['idle'])
        plain,first,live=execute('')
        observed,full,review=execute('acceptance')
        self.assertTrue(torch.equal(plain,observed))
        self.assertNotIn('requests',first['replica_axis']['steps'][0])
        self.assertEqual(live['replica_axis']['omitted'],1)
        self.assertEqual(review['replica_axis']['omitted'],0)
        self.assertEqual(live['attempts'],review['attempts'])
        self.assertEqual(live['attempts']['consumed'],len(rig.layers)*6)
        self.assertEqual(live['reader_routes'],review['reader_routes'])
        paths=set(first['physical_reads'])
        with self.assertRaisesRegex(ValueError,'DP_QUERY_ATTRIBUTION_REQUIRED'):
            check_axis(first,1,paths,False,{})
        self.assertEqual(len(check_axis(full,1,paths,False,{})[0]),2)

    def test_weight_selection_is_explicit_and_closed(self):
        for v in (None, '', '3,3','003,7', '7,3','3-7', '2,', '*'):
            with self.subTest(v=v), self.assertRaises(ValueError):
                replica.weight_subset(v)
        with self.assertRaisesRegex(ValueError,'WEIGHT_EXPLICIT'):
            self.make(0,replica.local.PERSISTENT)
        with self.assertRaisesRegex(ValueError,'PARTIAL_LAYER_MATCH|LAYERS'):
            self.make(0,replica.local.PERSISTENT,weight_layers=(0,3))
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-dp-persistent',
                        DCAT_DEDICATED_DP='isolated-q4-2x1',DCAT_DP_WEIGHT_LAYERS='3,19,39'):
            self.assertTrue(worker.dp_queries() and worker.snapshot_task())
            self.assertEqual(worker.scope(),replica.local.PERSISTENT)
            layers=worker.dp_layers()
            _,inv=self.make(0,worker.scope(),weight_layers=layers)
            w=inv.targets[replica.WEIGHTS[0]]
            s=inv.targets[replica.SCALES[0]]
            self.assertEqual(len(w.scope.physical),6)
            self.assertEqual(len(s.scope.physical),20)
            self.assertNotEqual(s.scope.selection,w.scope.selection)
            d=deepcopy(w.facts['dispatch'])
            self.assertEqual(len(replica.weight_paths(d,layers)),6)
            with self.assertRaises(ValueError):
                replica.weight_paths(d,(3,19))
            d['readers'][0]['index']=d['readers'][1]['index']
            with self.assertRaises(ValueError):
                replica.weight_paths(d,layers)

    def test_scale_writes_use_independent_backups_and_verified_replica_columns(self):
        self.exercise_snapshot('weight_scale')

    def test_weight_pairs_only_selected_layers_restore_and_reopen(self):
        self.exercise_snapshot('weight',(3,19,39))

    def test_tp2_different_shards_and_replicated_index(self):
        from test_snapshot_ownership import group
        for mode,layers in [('weight',(3,19,39)),('weight_scale',None)]:
            with self.subTest(mode=mode):
                self.owners=Owners.bind(*group(2))
                self.exercise_snapshot(mode,layers)

    def exercise_snapshot(self,mode,weight_layers=None):
        import torch
        from test_projection_snapshots import local_step
        from fault_injection.b3.service_projection_snapshots import check_group
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-dp-scales',DCAT_DEDICATED_DP='isolated-q4-2x1'):
            self.assertTrue(worker.dp_queries() and worker.snapshot_task())
            self.assertEqual(worker.scope(),replica.SCALES)
            name,=worker.scope()
            self.assertEqual(replica.local.CONTRACTS[name].mode,'weight_scale')
        names=replica.SCALES
        if weight_layers:
            names=replica.local.PERSISTENT
            name,=replica.WEIGHTS
        pairs=[]
        for rank in self.owners.members:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(13)
                pairs.append(self.make(rank,names,weight_layers=weight_layers))
        env=[inv.identity for _,inv in pairs]
        width=len(self.owners.tp[0])
        boots={str(r):b for r,b in zip(self.owners.members,self.owners.boots,strict=True)}
        sites=[inv.discovery([name],boots)[name] for _,inv in pairs]
        self.assertTrue(all(s['reason']=='ValueError SERVICE_READ_ONLY' for s in sites))
        replica.verify_sites(sites,self.owners,env,name,weight_layers=weight_layers)
        if width>1:
            for label in ('world','worker_rank','dp','ep','tp'):
                drift=deepcopy(env)
                # Even a unanimous new world order or mirrored worker-label
                # permutation may not reuse the previous generation's sites.
                for x in drift:
                    info=x['replica']
                    if label=='worker_rank':
                        info[label]=1-info[label]
                    else:
                        info[label]=info[label][::-1]
                with self.subTest(label=label), self.assertRaises(ValueError):
                    replica.verify_sites(sites,self.owners,drift,name,weight_layers=weight_layers)
        if weight_layers:
            with self.assertRaises(ValueError):
                replica.verify_sites(sites,self.owners,env,name,weight_layers=(3,))
        original=[{k:pin.methods[0].weight.detach().clone() for k,pin in inv.cache.pins.items()
                   if k[0] in ('qkv','qsa_index')} for _,inv in pairs]
        bindings=[replica.ProducerBinding(rig.runner,inv.targets[name],rig.ops) for rig,inv in pairs]
        for generation in (1,2):
            stamp=dict(owner='unit',service=self.owners.service,generation=generation,action='enable')
            def row(i,stage,operation,stamp,receipt):
                return dict(**stamp,name=name,site=sites[i]['site'],witness=sites[i]['witness'],
                            rank=self.owners.members[i],engine=i//width,boot=self.owners.boots[i],ok=True,synchronized=True,
                            stage=stage,operation=operation,**receipt)
            before=[row(i,'drained','on',stamp,local_step(b,'drained',stamp,name))
                    for i,b in enumerate(bindings)]
            replica.verify_copies(before,self.owners)
            proof=replica.snapshot_copies(sites,before,self.owners,'drained')
            self.assertGreater(proof['tp_columns'],0)
            self.assertEqual(proof['replicated']*width,proof['tp_columns'])
            self.assertEqual(set(before[0]['undo']['before']),set(before[1]['undo']['before']))
            applied=[row(i,'applied','on',stamp,local_step(b,'applied',stamp,name))
                     for i,b in enumerate(bindings)]
            check_group(mode,sites,before,applied)
            for (_,inv),values in zip(pairs,original,strict=True):
                for key,weight in values.items():
                    affected=bool(weight_layers and key[1] in weight_layers)
                    self.assertEqual(not torch.equal(weight,inv.cache.pins[key].methods[0].weight),affected)
            applied_proof=replica.snapshot_copies(sites,applied,self.owners,'applied')
            if weight_layers:
                self.assertEqual(proof['protected'],applied_proof['protected'])
                self.assertEqual(len(proof['protected']['untouched']),2*(10-len(weight_layers)))
                bad=deepcopy(applied)
                bad[0]['protected']['sha256']='a'*64
                with self.assertRaisesRegex(ValueError,'PROTECTED_COPIES'):
                    replica.snapshot_copies(sites,bad,self.owners,'applied')
                if width>1:
                    p=proof['protected']
                    self.assertNotEqual(p['columns'][0]['sha256'],p['columns'][1]['sha256'])
                    # One unselected index changed on BOTH copies of a TP
                    # column would pass a check confined to DP peers.
                    for role,outliers,refusal in [('qsa_index',(1,3),'DOMAINS'),
                                                   ('qkv',(3,),'COPIES')]:
                        bad=deepcopy(applied)
                        for i in outliers:
                            with torch.random.fork_rng(devices=[]):
                                torch.manual_seed(13)
                                rig,inv=self.make(self.owners.members[i],names,
                                    weight_layers=weight_layers,different=role)
                            extra=replica.ProducerBinding(rig.runner,inv.targets[name],rig.ops)
                            bad[i]['protected']=extra.protected()
                            self.assertNotEqual(bad[i]['protected'],applied[i]['protected'])
                        with self.subTest(protected=role), self.assertRaisesRegex(ValueError,refusal):
                            replica.snapshot_copies(sites,bad,self.owners,'applied')
                    bad=deepcopy(before)
                    for i in (0,2):
                        bad[i]['unmodified']['protected'].pop('parts')
                    with self.assertRaisesRegex(ValueError,'PROTECTED_DOMAINS'):
                        replica.snapshot_copies(sites,bad,self.owners,'drained')
                obj,key,_,_,_=bindings[0].live.pins[-1]
                with patch.object(obj,key,lambda *a: None),self.assertRaisesRegex(ValueError,'PROTECTED_HOOK'):
                    bindings[0].protected()
            for phase,rows,fields in [('drained',before,('undo','before')),('applied',applied,('written','modified'))]:
                for bad in ('rank','main','index','owner','generation'):
                    altered=deepcopy(rows)
                    other=altered[-1]
                    if bad in ('main','index'):
                        copies=other[fields[0]][fields[1]]
                        key=next(k for k in copies if ('indexer' in k)==(bad=='index'))
                        copies[key]['sha256']='f'*64
                    else:
                        other[bad]='foreign'
                    with self.subTest(phase=phase,bad=bad), self.assertRaises(ValueError):
                        replica.snapshot_copies(sites,altered,self.owners,phase)
            for b,(rig,_) in zip(bindings,pairs,strict=True):
                sched=NS(length=4,num_scheduled_tokens={'first':3,'second':1},total_num_scheduled_tokens=4)
                rig.runner.execute_model(sched,None,True)
                self.assertFalse(b.snapshot()['readers'])
                for _ in range(2):
                    rig.runner.execute_model(sched)
                self.assertEqual(b.snapshot()['events']['persistent_reads'],4*len(weight_layers) if weight_layers else 40)
            stop=dict(stamp,action='disable')
            after=[]
            for i,b in enumerate(bindings):
                b.step('drained',stop,name)
                receipt=b.step('applied',stop,name)
                after.append(row(i,'applied','off',stop,dict(receipt,binding=None)))
            self.owners.clean(before,after)
            for (_,inv),values in zip(pairs,original,strict=True):
                for key,weight in values.items():
                    self.assertTrue(torch.equal(weight,inv.cache.pins[key].methods[0].weight))
            altered=deepcopy(after)
            altered[1]['physical_recovery'][0]['byte_equal']=False
            with self.assertRaisesRegex(ValueError,'RECOVERY_BYTES'):
                self.owners.clean(before,altered)

class ReplicaScope(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_command_bound_paths_and_task_drift(self):
        import asyncio
        from unittest.mock import AsyncMock
        from dcatpfi_tools.service_dedicated import PairedControl
        name,=replica.WEIGHTS
        key='dcat-'+'a'*32
        ctrl=object.__new__(PairedControl)
        ctrl.service='unit'
        ctrl.members=(0,1)
        ctrl.prefix=True
        ctrl.rehearsal=ctrl.grouped=ctrl.v41=False
        ctrl.replicated_snapshots=ctrl.replicated_queries=ctrl.producers=True
        ctrl.weight_layers=(3,19)
        ctrl.gate=NS(quarantined=False,inflight=0)
        ctrl.lock=asyncio.Lock()
        ctrl.timeout=2
        ctrl.current=None
        ctrl.generation=0
        ctrl.environment=lambda *args: {}
        ctrl.switch=AsyncMock(return_value=dict(exit_code=0))
        site='language_model.model.layers.*.self_attn.*'
        paths=tuple(f'language_model.model.layers.{i}.self_attn.{role}'
                    for i in ctrl.weight_layers for role in ('qkv_proj','indexer.index_qk_proj'))
        record=dict(site=site,bound_paths=paths,discovery={},permit='cpu')
        ctrl.resolve=AsyncMock(return_value={name:record})
        async def submit(target):
            return await ctrl.command('enable',dict(owner=key,name=name,target_filter=target))
        criteria=replica.weight_filter(ctrl.weight_layers)
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-dp-persistent',
                        DCAT_DEDICATED_DP='isolated-q4-2x1',DCAT_DP_WEIGHT_LAYERS='3,19'):
            for bad in (None,replica.FILTER,dict(criteria,layers='3'),dict(criteria,layers='3,19,39')):
                self.assertNotEqual((await submit(bad))['exit_code'],0)
            record['bound_paths']=paths+('language_model.model.layers.35.self_attn.qkv_proj',)
            self.assertNotEqual((await submit(criteria))['exit_code'],0)
            self.assertEqual(ctrl.generation,0)
            ctrl.switch.assert_not_called()
            record['bound_paths']=paths
            self.assertEqual((await submit(criteria))['exit_code'],0)
            ctrl.switch.assert_awaited_once()
            with patch.dict(os.environ,DCAT_DP_WEIGHT_LAYERS='3'):
                with self.assertRaisesRegex(ValueError,'TASK_DRIFT'):
                    await submit(criteria)
