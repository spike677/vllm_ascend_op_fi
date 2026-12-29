"""A full DP2/V4.1 read-only capture assembled with real binding methods on CPU."""
import asyncio
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_discovery as discovery
from dcatpfi_tools.service_v41_replay import ReplayObserver, QueryReplayReview
from dcatpfi_tools.service_replicas import capture_id, merge_views
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_projection_binding import BoundInventory, stamp
from fault_injection.b3.service_v41_links import AttentionLinks
from test_projection_manifest import release
from test_discovery_report import CAT, NAME, SHA, startup
from test_v41_links import fixture


def prepare(*, dense=False, observe=None):
    digest, doc = release()
    result = asyncio.run(startup(8))
    runner, _, _, layers = fixture()
    if dense:
        import torch
        for i, layer in enumerate(layers):
            modules = [layer.self_attn.wq_b]
            if layer.self_attn.indexer is not None:
                modules.append(layer.self_attn.indexer.wq_b)
            for mod in modules:
                width = mod.weight.shape[1]
                mod.weight = torch.empty(mod.weight.shape,dtype=torch.int8)
                mod.weight_scale = torch.empty(width,dtype=torch.bfloat16)
                mod.weight_scale_fp32 = torch.empty(width,dtype=torch.float32)
    for identity, row in zip(result['identity'], result['sites'], strict=True):
        if observe:
            identity['runtime']['runner'] = 'v2'
        cache = BoundInventory(runner,identity,identity['boot'],digest,doc['models']['v41'])
        links = AttentionLinks(cache,runner,identity)
        worker = SimpleNamespace(model_runner=runner, _dcat_service_identity=identity,
                                 _dcat_projection_cache=(cache,None),
                                 _dcat_projection_attention=(links,None))
        discovery.projection_sites(worker,[NAME],row)
        if observe:
            observe(worker)
    return json.loads(json.dumps(result)), (digest,doc)


def observe_step(worker, *, compact=True, trim_cut=True):
    """One 137-row local prefill (134 retained), one all-dummy peer."""
    import torch
    from test_v41_v2_rows import sample
    from fault_injection.b3 import service_v41_v2_rows
    runner = worker.model_runner
    engine = worker._dcat_service_identity['replica']['engine']
    owner, body, batch, context = sample(trim_cut=trim_cut,peer=bool(engine),dummy=bool(engine))
    cfg = runner.vllm_config.model_config.hf_text_config
    cut = max(cfg.kv_source_layer_ids)
    layers = runner.model.language_model.model.layers
    layers[cut].write_kv = body.layers[4].write_kv
    layers[cut].self_attn.v41_impl.swa_prefix = 'first.swa'
    body.layers = layers
    body.config = cfg
    body.decoder_replay_start = cut + int(not trim_cut)
    body.end_layer = len(layers)
    runner.model_state = owner
    state = owner.decoder_replay_state
    state.layers.window = cfg.sliding_window
    state.dp_tokens = torch.tensor([134,12] if compact else [144,12])
    context.dp_metadata.num_tokens_across_dp_cpu = state.dp_tokens.clone()
    if not engine:
        batch.num_tokens = 137
        batch.num_tokens_after_padding = 144
        batch.query_start_loc = torch.tensor([0,131,136,137])
        batch.query_start_loc_np = batch.query_start_loc.numpy()
        batch.positions = torch.tensor(list(range(6,137))+[3,4,5,6,7,11]+[0]*7)
        batch.seq_lens = torch.tensor([137,8,12])
        batch.is_padding = torch.tensor([False]*137+[True]*7)
        state.num_actual_tokens = state.num_tokens = state.layers.num_actual_rows = 134
        state.rows = state.layers.rows = torch.arange(3,137)
        state.offsets = torch.tensor([0,128,133,134])
        state.dropped_before.gpu = torch.tensor([0,3,3,3])
        state.dropped_before.np = state.dropped_before.gpu.numpy()
        state.positions = batch.positions[3:137]
        context.is_padding = state.padding = torch.zeros(134,dtype=torch.bool)
        state.replay_start = torch.tensor([9,2,0])
    if not compact:
        state.layers.context_factory = state.layers.rows = None
        context.is_padding = batch.is_padding
    # Only vendor module identity is unavailable in this CPU fixture.
    with patch.object(service_v41_v2_rows,'_stack'):
        observer = ReplayObserver(worker,owner,body)
    item = observer.observe(batch,original_execution=torch.tensor([144,12]),
                            context=context,generation=3,ordinal=12)
    assert observer.finish()==item['projection']
    return item, observer


def rebind_links(record, pos):
    # Recompute a valid local assertion to exercise independent group checks.
    links = record['sites'][pos]['projection_inventory']['attention']
    identity = record['identity'][pos]
    links['links_sha256'] = fingerprint(dict(rows=links['layers'], upstream=links['upstream_unresolved'],
        worker=stamp(identity), epoch=identity['boot'], manifest=links['manifest']))


class ReplicaReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original, cls.plan = prepare(dense=True)

    def setUp(self):
        mock = patch('fault_injection.b3.service_projection_plan.installed',return_value=self.plan)
        mock.start()
        self.addCleanup(mock.stop)
        self.rec = deepcopy(self.original)

    def read(self, **kw):
        summary = merge_views([self.rec],**kw)
        self.assertFalse(summary['qualification_granted'] or summary['control_enabled'])
        view = summary['query_inventory']
        self.assertFalse(view['control_enabled'] or view['calls_observed'] or view['qualification_granted'])
        return view

    def test_replay_bound_to_startup_owners(self):
        records = []
        def capture(worker):
            row, obs = observe_step(worker)
            records.append(row)
            with patch.object(worker.model_runner, 'model_state', object()):
                with self.assertRaisesRegex(Exception,'REPLAY_REPLACED'):
                    obs.finish()
        raw, _ = prepare(observe=capture)
        bound = QueryReplayReview(raw,SHA)
        def run(rows):
            return bound.step(rows,generation=3,ordinal=12)
        out = run(records[::-1])
        local, peer = (out['engines'][k] for k in (0,1))
        self.assertTrue(local['separate_full_kv_write_expected'])
        self.assertEqual(local['cut_kv_axis'],'original')
        self.assertEqual([local[k]['valid'] for k in ('original','first_swa','replay')],[137,134,134])
        self.assertNotEqual(local['first_swa']['floor_sha256'],local['replay']['floor_sha256'])
        self.assertEqual([local['index_axes'][k] for k in ('14','20','24')],
                         ['original','first_swa','replay'])
        self.assertEqual(peer['mode'],'peer_only')
        self.assertFalse(peer['separate_full_kv_write_expected'])
        self.assertEqual(peer['cut_kv_axis'],'replay')
        self.assertEqual(peer['replay']['valid'],0)
        self.assertFalse(out['qualification_granted'] or out['operator_consumption_proven']
                         or out['control_enabled'] or out['activation_granted'])
        for k, v, reason in (('projection',records[0]['projection'],'REPLAY_PROJECTION'),
                             ('generation',2,'REPLAY_STEP'),('boot','stale','REPLAY_STEP')):
            with self.assertRaisesRegex(Exception,reason):
                run(records[:-1]+[dict(records[-1],**{k:v})])
        with self.assertRaisesRegex(Exception,'REPLAY_MEMBERS'):
            run(records[:-1])
        with self.assertRaisesRegex(Exception,'REPLAY_CUT_LAYER'):
            run([dict(row,plan=[4,4,8]) for row in records])
        with self.assertRaisesRegex(Exception,'REPLAY_STARTUP_OWNER'):
            QueryReplayReview(raw,'a'*64)
        raw['identity'][-1]['boot'] = 'old'
        with self.assertRaisesRegex(Exception,'REPLAY_ROSTER_DRIFT'):
            run(records)

    def test_next_layer_or_no_replay(self):
        for compact in (True,False):
            rows = []
            def capture(worker):
                rows.append(observe_step(worker,compact=compact,trim_cut=False)[0])
            raw, _ = prepare(observe=capture)
            proof = QueryReplayReview(raw,SHA).step(rows,generation=3,ordinal=12)
            for item in proof['engines'].values():
                self.assertFalse(item['separate_full_kv_write_expected'])
                self.assertEqual(item['cut_kv_axis'],'original')
                self.assertEqual(item['index_axes']['20'],'original')
                self.assertEqual(item['index_axes']['24'],'replay' if compact else 'original')
                self.assertIsNone(item['first_swa'])

    def test_two_engines_use_tp_order_not_rank_number(self):
        v = self.read()
        self.assertTrue(v['complete'])
        self.assertEqual(v['bound_layers'], list(range(40)))
        self.assertEqual(v['index_sources'], [2,8,14,20,24,28,32,36])
        self.assertEqual(v['replicated_index_heads'], 32)
        self.assertEqual([x['rank'] for x in v['workers']],self.rec['members'])
        self.assertEqual([x['main_heads'] for x in v['workers']],[[8*i,8*(i+1)] for i in range(8)]*2)
        self.assertEqual(len({x['links'] for x in v['workers']}),16)
        rows = v['local_readers']
        self.assertEqual(rows[20]['candidate_producer'],None)
        self.assertTrue(rows[20]['is_candidate_source'])
        self.assertEqual(rows[28]['candidate_producer'],20)
        self.assertEqual(rows[39]['kv_source_layer'],20)
        self.assertEqual(rows[39]['index_source_layer'],36)
        self.assertEqual(rows[2]['route'],'cv_quantize_matmul')
        self.assertEqual(v['artifact_scope'],'public_candidate_not_field')

    def test_independent_partition_and_reader_rejections(self):
        for i, key, value, missing, reason in (
                (5,'local_heads',[48,56],[5],'V41_MAIN_PARTITION'),
                (24,'index_partition',dict(layout='replicated',heads=[0,4]),range(24,28),'V41_INDEX_REPLICA'),
                (28,'candidate_producer',24,range(28,32),'V41_SOURCE_CHAIN'),
                (39,'kv_source_layer',36,[39],'V41_SOURCE_CHAIN'),
                (20,'index_source_layer',14,range(20,40),'V41_SOURCE_CHAIN'),
                (19,'main_route','module',[19],'V41_READER_DISAGREEMENT'),
                (7,'weight','bad.path',[7],'V41_QUERY_OWNER')):
            with self.subTest(key=key):
                self.rec = deepcopy(self.original)
                self.rec['sites'][-1]['projection_inventory']['attention']['layers'][i][key] = value
                rebind_links(self.rec,-1)
                v = self.read()
                self.assertFalse(v['complete'])
                self.assertEqual(set(v['bound_layers']),set(range(40))-set(missing))
                self.assertEqual(v['unresolved'][str(i)][0],
                                 dict(rank=self.rec['members'][-1],reason=reason))

    def test_stale_or_missing_report(self):
        for failure, reason in (('boot','INVENTORY_BINDING'),('links','V41_LINK_IDENTITY'),
                                ('missing','projection_inventory'),('wrong','V41_MANIFEST')):
            with self.subTest(failure=failure):
                self.rec = deepcopy(self.original)
                row = self.rec['sites'][8]
                if failure=='boot':
                    row['projection_inventory'] = self.rec['sites'][0]['projection_inventory']
                elif failure=='links':
                    row['projection_inventory']['attention'] = self.rec['sites'][0]['projection_inventory']['attention']
                elif failure=='missing':
                    row.pop('projection_inventory')
                else:
                    row['projection_inventory']['artifact_scope']='development_dummy'
                v = self.read()
                self.assertFalse(v['candidate_only'] or v['complete'])
                self.assertIn(reason,v['reason'])

    def test_second_engine_loses_publisher(self):
        links = self.rec['sites'][14]['projection_inventory']['attention']
        links['layers'].pop(20)
        links['unresolved']['20']='V41_SHARED_REPLACED'
        rebind_links(self.rec,14)
        v = self.read()
        self.assertEqual(v['index_sources'],[2,8,14])
        self.assertEqual(v['bound_layers'],list(range(20)))
        self.assertIn(20,v['unresolved']['39'][0]['upstream'])

    def test_missing_worker_is_not_an_incomplete_site(self):
        self.rec['sites'].pop()
        with self.assertRaisesRegex(ValueError,'API_WORKERS'):
            self.read()

    def test_recheck_before_stop(self):
        self.rec.update(phase='before_stop', operation=capture_id(self.rec['frontend'],'before_stop'),
                        startup_sha256=sha256(json.dumps(self.original,sort_keys=True,
                                                       ensure_ascii=False).encode()).hexdigest())
        self.assertTrue(self.read(startup=[self.original])['complete'])
        worker = self.rec['identity'][12]
        proof = self.rec['sites'][12]['projection_inventory']
        proof['records'][1]['layout_sha256']='f'*64
        proof['binding']=fingerprint(dict(epoch=worker['boot'],identity=stamp(worker),
                                          selection=proof['selection'],records=proof['records']))
        v = self.read(startup=[self.original])
        self.assertFalse(v['complete'])
        self.assertIn('V41_BINDING_DRIFT',v['reason'])

    def test_scope_budget_keeps_replicas_and_derived_tensors(self):
        storage = self.read()['storage']
        self.assertTrue(storage['complete'])
        self.assertFalse(storage['allocated'] or storage['headroom_verified'])
        self.assertEqual(len(storage['workers']),16)
        for proof in storage['workers']:
            weight = proof['modes']['weight']
            scale = proof['modes']['weight_scale']
            self.assertEqual((weight['allocations'],weight['resident_bytes']),(48,240<<20))
            self.assertEqual(weight['gaps'],[dict(reason='SET_LIMIT',excess=112<<20)])
            self.assertFalse(weight['within_scope'])
            self.assertTrue(scale['within_scope'])
            self.assertEqual((scale['allocations'],scale['resident_bytes']),(96,48*4096*6))
        # Tampering with a budget must never cause discovery to authorize a write.
        proof = self.rec['sites'][10]['projection_inventory']['query_storage']
        proof['modes']['weight'].update(gaps=[],within_scope=True)
        view = self.read()
        self.assertTrue(view['complete'])
        self.assertFalse(view['storage']['complete'])
        self.assertIn('V41_QUERY_LIMITS',view['storage']['reason'])
        proof['modes']['weight']['resident_bytes'] //= 2
        view = self.read()
        self.assertIn('V41_QUERY_FOOTPRINT',view['storage']['reason'])

    def test_storage_totals_need_field_evidence(self):
        storage = self.read()['storage']
        self.assertEqual(storage['all_workers_bytes'],dict(
            weight=16*(240<<20),weight_scale=16*48*4096*6))
        self.assertEqual(len({x['fields_sha256'] for x in storage['workers']}),1)
        for change in (dict(allocations=95,logical=95,resident_bytes=1163264),
                       dict(storage='host'),dict(largest_bytes=1),dict(aliases=[['a','b']])):
            with self.subTest(change=change):
                self.rec=deepcopy(self.original)
                data=self.rec['sites'][9]['projection_inventory']['query_storage']
                data['modes']['weight_scale'].update(change)
                view=self.read()
                self.assertTrue(view['complete'])
                self.assertFalse(view['storage']['complete'])
                self.assertIn('V41_STORAGE_TOTALS_weight_scale',view['storage']['reason'])
        for change,reason in (('old','V41_STORAGE_RECEIPT'),('stale','V41_STORAGE_PIN'),
                              ('wrong_size','V41_STORAGE_FIELDS'),('extra','V41_STORAGE_PATHS')):
            with self.subTest(change=change):
                self.rec=deepcopy(self.original)
                data=self.rec['sites'][8]['projection_inventory']['query_storage']
                if change=='old':
                    del data['layout']
                else:
                    layout=data['layout']
                    part=next(iter(layout.values()))
                    if change=='stale':
                        part['pin']='9'*64
                    if change=='wrong_size':
                        part['fields']['weight_scale_fp32']=16383
                    if change=='extra':
                        layout['unknown']=part
                    data['layout_sha256']=fingerprint(dict(binding=data['binding'],layout=layout))
                storage=self.read()['storage']
                self.assertFalse(storage['complete'])
                self.assertIn(reason,storage['reason'])

    def test_mixed_derivatives_equal_size_distinct_owners(self):
        # A uniformly missing optional FP32 copy has a different footprint.
        # Equal totals on two ranks still cannot substitute for field ownership.
        def omit(site, ordinal):
            data = site['projection_inventory']['query_storage']
            layout = data['layout']
            part = layout[sorted(layout)[ordinal]]
            removed = part['fields'].pop('weight_scale_fp32')
            mode = data['modes']['weight_scale']
            mode['resident_bytes'] -= removed
            mode['allocations'] -= 1
            mode['logical'] -= 1
            data['layout_sha256'] = fingerprint(dict(binding=data['binding'],layout=layout))
        for site in self.rec['sites']:
            omit(site,0)
        storage = self.read()['storage']
        self.assertTrue(storage['complete'])
        self.assertEqual(storage['all_workers_bytes']['weight_scale'],16*(48*4096*6-16384))
        self.rec['sites'][-1] = deepcopy(self.original['sites'][-1])
        omit(self.rec['sites'][-1],1)
        result = self.read()
        self.assertTrue(result['complete'])
        self.assertFalse(result['storage']['complete'])
        self.assertIn('V41_DERIVATIVE_PLACEMENT',result['storage']['reason'])

    def test_expanded_tensors_are_not_dense_budget_evidence(self):
        runner, identity, cache, _ = fixture()
        from fault_injection.b3.service_v41_links import query_footprint
        report = query_footprint(cache,len(identity['tp']),cache.view(
            runner,identity,identity['boot'])['binding'])
        self.assertFalse(report['physical_layout_complete'])
        self.assertTrue(any(g['reason']=='PHYSICAL_LAYOUT' for g in report['unresolved']))
        self.rec['sites'][12]['projection_inventory']['query_storage'] = report
        info = self.read()['storage']
        self.assertFalse(info['complete'])
        self.assertEqual(info['workers'][12]['reason'],'PHYSICAL_LAYOUT_UNPROVEN')

    def test_full_recovery_and_partial_storage_are_distinct(self):
        from dcatpfi_tools.service_discovery_report import summarize
        from dcatpfi_tools.b3_public_names import service_public_names
        both={k:v for k,v in service_public_names().items() if v['source_rows'] in ([2],[21])}
        def options():
            r=summarize(self.rec,both,SHA)['recovery_options']
            return {x['mode']:x for x in r.values()}
        by_mode=options()
        w,s=by_mode['weight']['snapshot'],by_mode['weight_scale']['snapshot']
        self.assertEqual(w['static_scope'],'QUERY_AND_INDEX_ONLY')
        self.assertEqual(w['static_status'],'LIMIT_EXCEEDED')
        self.assertEqual(w['all_workers_bytes'],16*(240<<20))
        self.assertEqual(s['static_status'],'WITHIN_STATIC_LIMITS')
        self.assertFalse(s['headroom_verified'])
        for v in by_mode.values():
            self.assertEqual(v['full_scope']['strategy'],'NATIVE_RELOAD_PENDING')
            self.assertIsNone(v['selected_strategy'])
            self.assertFalse(v['recovery_proven'])
        del self.rec['sites'][12]['projection_inventory']['query_storage']
        for v in options().values():
            self.assertEqual(v['snapshot']['static_scope'],'UNVERIFIED')
            self.assertNotIn('static_status',v['snapshot'])

    def test_local_report_exposes_only_static_bounds(self):
        from dcatpfi_tools.service_discovery_report import summarize, lines
        result = summarize([self.rec], CAT, SHA)
        display = '\n'.join(lines(result,True))
        self.assertIn('按 TP 组核到 40 层',display)
        self.assertIn('251,658,240 字节',display)
        self.assertIn('超出单秩上限',display)
        self.assertIn('1,179,648 字节',display)
        self.assertIn('1,179,648 字节，上限 4,194,304 字节，未超出静态上限',display)
        self.assertIn('未取得写入资格',display)
        self.assertFalse(result['control_enabled'] or result['qualification_granted'])
        self.assertEqual(next(iter(result['variants'].values()))['stage'],'inventory')
        self.rec['sites'][8]['projection_inventory']['attention']['layers'][24]['local_heads']=[1,9]
        rebind_links(self.rec,8)
        display = '\n'.join(lines(summarize([self.rec], CAT, SHA), True))
        self.assertIn('第 24 层 · 秩 ',display)
        self.assertIn('V41_MAIN_PARTITION',display)
        self.assertIn('上游层 [24]',display)

class ProjectionPlanTests(unittest.TestCase):
    """A single CPU census. No V4.1 activation, live placement or load is inferred."""
    def exercise_sessions(self,plan,ids,workers):
        from fault_injection.b3.service_composite import CompositePlan, CompositeSession
        from test_service_composite import Policy
        sessions=[]
        for identity,(calls,specs) in zip(ids,workers,strict=True):
            policy=Policy()
            policy.roles,policy.method=plan.roles,plan.policy
            local=CompositePlan.resolve(plan.name,identity,specs,policy)
            self.assertEqual(local.service,plan.service)
            sessions.append(CompositeSession(local,calls))
        stamp=dict(service=plan.service,owner='cpu',generation=1)
        for action in ('enable','disable'):
            for phase in ('drained','applied'):
                for obj in sessions:
                    obj.step(phase,dict(stamp,action=action),plan.name,operation=action)
            if action=='enable':
                reports=json.loads(json.dumps([s.status() for s in sessions]))
                plan.check(reports,'CPU_SCOPE')
                self.assertTrue(all(not b['idle'] for r in reports for b in r['branches'].values()))
        for obj in sessions:
            self.assertTrue(obj.audit()['restored'])
            self.assertEqual([k for phase,k in obj.runner if phase=='applied'],
                             [*plan.roles,*reversed(plan.roles)])
        # The last adapter set partially installs. Local compensation plus
        # group rollback must release every prepared branch exactly once.
        stamp.update(generation=2,action='enable')
        sessions[-1].branches['shared_down'].fail=True
        for obj in sessions:
            obj.step('drained',stamp,plan.name,operation='retry')
        for obj in sessions[:-1]:
            obj.step('applied',stamp,plan.name,operation='retry')
        with self.assertRaisesRegex(ValueError,'partial'):
            sessions[-1].step('applied',stamp,plan.name,operation='retry')
        for obj in sessions:
            self.assertTrue(obj.step('rolled_back',stamp,plan.name,operation='retry')['restored'])
            self.assertTrue(obj.audit()['restored'])
            self.assertEqual([k for phase,k in obj.runner if phase=='rolled_back'],list(reversed(plan.roles)))
        return reports

    def test_five_branch_service(self):
        import torch
        from test_expert_slots import attach
        from test_service_composite import Binding
        from fault_injection.b3 import service_combined_scope as scope
        from fault_injection.b3.service_snapshot_ownership import Owners
        from fault_injection.b3.service_projection_plan import branch_axes
        from fault_injection.b3.service_projection_binding import SUFFIX
        digest,doc=release()
        product=doc['models']['v41']
        axes=branch_axes(product)
        self.assertEqual(tuple(axes),('query','index_query','shared_gate_up','shared_down','experts'))
        self.assertEqual([len(v) for v in axes.values()],[40,8,40,40,40])
        consumers=dict(query=('query_rope','mla'),
                       index_query=('index_query_rope','quantize_query','qli','prepare_indexer_indices','mla'),
                       shared_gate_up=('activation','shared_down'),shared_down=('shared_add',),
                       experts=('gate_up','activation','down','combine'))
        raw=asyncio.run(startup(8))
        ids=raw['identity']
        with patch('fault_injection.b3.service_projection_plan.installed',return_value=(digest,doc)):
            owners=Owners.bind(merge_views([raw]),ids)
        self.assertEqual((tuple(map(len,owners.tp)),len(owners.ep),len(ids)),((8,8),16,16))
        runner,_,_,layers=fixture()
        cfg=runner.vllm_config.model_config.hf_text_config
        cfg.moe_intermediate_size=4
        experts=[attach(layer,'v41',cfg,len(owners.ep)) for layer in layers]
        sites,workers=[],[]
        assigned=[set() for _ in experts]
        name=next(c['name'] for c in doc['contracts'] if c['row']==9)
        for x in ids:
            g=x['replica']
            rank=g['rank']
            ordinal=owners.ep.index(rank)
            for obj in experts:
                c=obj.moe_config
                c.sp_size,c.ep_rank,c.dp_rank=len(g['tp']),ordinal,g['engine']
                n=c.num_local_experts
                obj.ascend_expert_map.fill_(-1)[ordinal*n:(ordinal+1)*n]=torch.arange(n)
                self.assertEqual(c.tp_size,1)
            placement=[]
            for layer,(obj,seen) in enumerate(zip(experts,assigned,strict=True)):
                mapping=obj.ascend_expert_map
                slots=torch.where(mapping>=0)[0].tolist()
                self.assertTrue(seen.isdisjoint(slots))
                self.assertEqual(mapping[slots].tolist(),list(range(obj.moe_config.num_local_experts)))
                seen.update(slots)
                placement.append((layer,slots))
            cache=BoundInventory(runner,x,x['boot'],digest,product)
            view=cache.view(runner,x,x['boot'])
            self.assertEqual((view['referenced'],view['selected']),(168,168),cache.rejected)
            self.assertEqual(scope._sites(product,cache.prefix),cache.logical)
            self.assertFalse(view['executable'] or view['calls_observed'])
            links=AttentionLinks(cache,runner,x).view(runner,x)
            self.assertFalse(links['unresolved'] or links['upstream_unresolved'],links['unresolved'])
            row=links['layers'][26]
            self.assertEqual((row['layer_idx'],row['kv_source_layer'],row['index_source_layer']),(26,20,24))
            self.assertEqual(links['layers'][24]['candidate_producer'],20)
            offset=g['tp'].index(rank)*8
            self.assertEqual([r['layer_idx'] for r in links['layers'] if r['is_index_source']],
                             [2,8,14,20,24,28,32,36])
            for r in links['layers']:
                self.assertEqual(r['local_heads'],[offset,offset+8])
                self.assertEqual(r['index_partition'],dict(layout='replicated',heads=[0,32])
                                 if r['is_index_source'] else None)
            calls=[]
            bindings={k:Binding(k,calls,False) for k in reversed(axes)}
            specs=scope.physical_branches(cache,bindings)
            self.assertEqual(tuple(s.label for s in specs),tuple(axes))
            self.assertEqual(len({p for s in specs for p in s.writers}),168)
            self.assertEqual(sum(len(s.readers) for s in specs),400)
            workers.append((calls,specs))
            point=dict(name=name,rank=rank,boot=x['boot'],prefix=cache.prefix,
                       binding=fingerprint([view['binding'],links['links_sha256'],g,placement]))
            for spec in specs:
                label=spec.label
                keys=axes[label]
                targets=[(r,i,cache.logical[r,i]) for r,i in keys]
                self.assertTrue(all(p.endswith(SUFFIX[r]) for r,i,p in targets))
                self.assertIs(spec.binding,bindings[label])
                self.assertEqual(spec.writers,tuple(('dispatch',p) for _,_,p in targets))
                self.assertEqual(spec.readers,tuple((r,i,c) for r,i in keys for c in consumers[r]))
                point[label]=dict(ticket=fingerprint([point['binding'],spec.writers,spec.readers]))
            sites.append(point)
        with self.assertRaisesRegex(ValueError,'COMBINED_ADAPTERS'):
            scope.physical_branches(cache,{k:b for k,b in bindings.items() if k!='index_query'})
        with patch.dict(cache.pins):
            cache.pins.pop(('index_query',24))
            with self.assertRaisesRegex(ValueError,'COMBINED_MISSING_WRITER'):
                scope.physical_branches(cache,bindings)
        alias={('shared_gate_up',20),('shared_down',20)}
        with patch.dict(cache.aliases,{k:alias for k in alias}), \
                self.assertRaisesRegex(ValueError,'COMBINED_SHARED_OR_FUSED_STORAGE'):
            scope.physical_branches(cache,bindings)
        for layer in assigned:
            self.assertEqual(layer,set(range(cfg.n_routed_experts)))
        with patch.object(scope,'installed',return_value=(digest,doc)):
            plan=scope.service_plan(name,owners,sites,profile='v41')
            self.assertEqual(plan.roles,tuple(axes))
            self.assertEqual(len(set(plan.targets)),len(ids))
            self.assertEqual(plan.policy,'release_private')
            for row,policy in ((11,'release_private'),(20,'restore_borrowed_codes')):
                mechanism=next(c['name'] for c in doc['contracts'] if c['row']==row)
                other=scope.service_plan(mechanism,owners,[dict(s,name=mechanism) for s in sites],profile='v41')
                self.assertEqual((other.roles,other.policy),(tuple(axes),policy))
                self.assertNotEqual(plan,other)
            for row in (2,21):
                for spec in doc['contracts']:
                    if spec['row']==row:
                        with self.assertRaisesRegex(ValueError,'COMBINED_PRIMITIVE'):
                            scope.service_plan(spec['name'],owners,sites,profile='v41')
            a,b=sites[0],sites[-1]
            shifted=[dict(a,experts=b['experts']),*sites[1:-1],dict(b,experts=a['experts'])]
            self.assertNotEqual(scope.service_plan(name,owners,shifted,profile='v41').targets,plan.targets)
            frames=self.exercise_sessions(plan,ids,workers)
            for mutant in (frames[:-1],frames[::-1],[dict(frames[0],boot='old'),*frames[1:]]):
                with self.assertRaises(ValueError):
                    plan.check(mutant,'CPU_SCOPE')
            frames[-1]['branches'].pop('index_query')
            with self.assertRaises(ValueError):
                plan.check(frames,'CPU_SCOPE')
            with self.assertRaises(ValueError):
                scope.service_plan(name,owners,sites[:-1],profile='v41')
            # Logical availability alone cannot select the Qwen4 execution adapter.
            with self.assertRaises((KeyError,ValueError)):
                scope.service_plan(name,owners,sites,profile='q4')
