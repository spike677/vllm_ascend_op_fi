"""Native single and cross-engine planning. Never issue a permit or an RPC."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from dcatpfi_tools import service_dedicated_worker as worker, service_paired_commands as commands
from dcatpfi_tools.b3_public_names import service_export_names
from fault_injection.b3 import service_catalogue as c
from fault_injection.b3 import service_model_manifest as model, service_projection_plan as plans
from fault_injection.b3 import service_worker as sw
from fault_injection.b3.bindings import adapters, config, joint, topology
from fault_injection.b3.service_composite import BranchSpec, CompositePlan
from fault_injection.b3.service_persistent_spec import WEIGHT_NAME

ROOT = Path(__file__).resolve().parents[2] / 'models'
FOUR = [0, 2, 20, 21]
ARTIFACTS = {'config.json': 'a'*64, 'quant_model_description.json': 'b'*64}


def pc(dp, tp, ep):
    return NS(data_parallel_size=dp, tensor_parallel_size=tp, enable_expert_parallel=ep,
              pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1)


def hybrid(doc,expert,folder):
    from fault_injection.b3.bindings import single,linear
    from fault_injection.b3 import service_worker as sw,service_catalogue as c
    from fault_injection.b3 import service_model_manifest as model
    from fault_injection.b3.bindings import adapters
    from fault_injection.b3.bindings.config import _load
    from types import SimpleNamespace as NS
    from hashlib import sha256
    from unittest.mock import patch
    import json, torch, os
    doc['profile']='not_a_profile'
    architecture='CustomHybridMoEForCausalLM'
    doc['identity']=[dict(outer='custom',text='customtext',architecture=architecture,config_class=None)]
    g=doc['projection']['geometry']
    g.update(num_hidden_layers=1,num_experts=8,num_experts_per_tok=2)
    for k in ('layer_types','layer_rope_theta'):
        g[k]=g[k][:1]
    for f in doc['projection']['families']:
        f['layers']=[0]
    doc['projection']['weight_target']['layer']=0
    for role in (c.ROUTING,c.OVERFLOW):
        doc['layer_roles']['roles'][role.key]=expert['layer_roles']['roles'][role.key]
        doc['readers'][role.consumer]=expert['readers'][role.consumer]
    raw=model.encode(doc)
    (folder/'custom.model.json').write_bytes(raw)
    config=folder/'selected.json'
    config.write_text(json.dumps(dict(model='custom.model.json',model_sha256=sha256(raw).hexdigest())))
    filename=folder/'config.json'
    filename.write_text('{"unrelated": "new", "max_position_embeddings": 8192}')
    class SiluAndMul(torch.nn.Module):
        def forward(self,x):
            a,b=x.chunk(2,-1)
            return torch.nn.functional.silu(a)*b
    class SparseBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj=torch.nn.Identity()
            self.act_fn=SiluAndMul()
            self.down_proj=torch.nn.Identity()
            self.experts=torch.nn.Module()
            self.experts.routed_experts=torch.nn.Module()
        def forward(self,x):
            return self.down_proj(self.act_fn(self.gate_up_proj(x)))
    class Runner:
        def prepare_inputs(self,batch):return batch
        def execute_model(self,batch):
            self.prepare_inputs(batch)
            return self.model.get_submodule('model.layers.0.mlp')(batch.input)
    runner=Runner()
    runner.model=torch.nn.Module()
    runner.sampler=NS()
    for role in c.ROLES:
        for path in adapters.points(doc,role):
            obj=runner if role is c.SAMPLING else runner.model
            for part in path.split('.'):
                if not hasattr(obj,part):
                    setattr(obj,part,SparseBlock() if part=='mlp' else torch.nn.Module())
                obj=getattr(obj,part)
    hf=NS(architectures=[architecture],model_type='custom')
    mc=NS(hf_text_config=NS(model_type='customtext',**g),hf_config=hf,model=str(folder))
    runner.vllm_config=NS(model_config=mc)
    _load.cache_clear()
    model._pin.cache_clear()
    with patch.dict(os.environ,DCAT_CONFIG=str(config)):
        try:
            discovery=single.model_identity(runner)
            audit=discovery['metadata_audit']
            assert len(discovery['roles'])==18 and audit['config.json']=='diff'
            assert discovery['metadata']['config.json']==sha256(filename.read_bytes()).hexdigest()
            roles=discovery['roles']
            assert all(roles[k]['paths'] for k in ('expert_routing','expert_capacity','main_cache','mlp_output'))
            name=c.GATE_NAME
            cfg=dict(runner='v2',pp=1,pcp=1,dcp=1,eager=True,dbo=False,lora=False,external_kv=False,speculative=False)
            ident=dict(discovery,runtime=cfg,rank=0,tp=[0],ep=None,hardware='cpu',boot='b',
                       profile='linear',software=dict(sha256='a'*64),versions={},measure=False,plugin=False)
            facts,mod,adapter=linear.candidate(runner,ident,name)
            binding=sw.Binding(runner,mod,adapter,None,role=c.GATE)
            binding.site=facts['site']
            session=single.select(name,binding,ident,facts,'run')
            x=torch.tensor([[1.4,2.8,1.,2.],[2.4,5.6,2.,3.]],dtype=torch.bfloat16)
            batch=NS(num_scheduled_tokens={'x':2},input=x)
            rows=dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=['x'],token_row_ranges={'x':[0,2]})
            before=runner.execute_model(batch)
            with patch('fault_injection.b3.quant_squeeze_v2.request_rows',return_value=rows):
                for action in ('enable','disable'):
                    stamp=dict(service='run',owner='me',generation=1,action=action)
                    for stage in ('drained','applied'):
                        session.worker_step(stage,stamp,name,operation=action)
                    if action=='enable':
                        altered=runner.execute_model(batch)
                        assert not torch.equal(before,altered)
                        assert session.worker_status()['readers']==1
            assert torch.equal(before,runner.execute_model(batch)) and binding.audit()['hooks']==0
            hf.architectures=['Other']
            try:single.model_identity(runner)
            except ValueError:pass
            else:raise AssertionError('mismatched architecture')
            hf.architectures=[architecture]
            mc.hf_text_config.hidden_size+=1
            try:single.model_identity(runner)
            except ValueError:pass
            else:raise AssertionError('mismatched geometry')
            return dict(architecture=architecture,roles=len(roles),audit=audit,plan=list(session.branches),
                        injected=True,recovered=True,hooks=0)
        finally:
            _load.cache_clear()
            model._pin.cache_clear()


class NativePlans(unittest.TestCase):
    def setUp(self):
        from test_projection_manifest_cli import resource
        self.enterContext(patch.dict(os.environ))
        for key in list(os.environ):
            if key.startswith('DCAT_'):
                del os.environ[key]
        self.enterContext(patch.object(plans, 'checked_resource', side_effect=resource))
        self.enterContext(patch.object(topology, '_layout', None))
        for fn in (config._load, model._pin, plans.bundled):
            fn.cache_clear()
            self.addCleanup(fn.cache_clear)
        self.folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.full = json.loads((ROOT/'v41.model.json').read_bytes())

    def choose(self, doc):
        raw = model.encode(doc)
        cfg = self.folder / (doc['profile']+'.json')
        p = cfg.with_suffix('.model.json')
        p.write_bytes(raw)
        cfg.write_text(json.dumps(dict(model=p.name, model_sha256=sha256(raw).hexdigest())))
        os.environ['DCAT_CONFIG'] = str(cfg)
        config._load.cache_clear()
        model._pin.cache_clear()
        return model.service(check_request=True).release

    def reject(self, doc):
        raw = model.encode(doc)
        with self.assertRaises(ValueError):
            model.Selection(doc['profile'], 'external', sha256(raw).hexdigest(), raw)

    def test_custom_architecture_has_real_session_and_audit(self):
        result=hybrid(json.loads((ROOT/'muse15_bf16.model.json').read_bytes()),self.full,self.folder)
        self.assertEqual(result['plan'],['shared_gate'])

    def test_pcp_and_router_declarations(self):
        doc=model.builtin('q4',revision=2)
        doc['layer_roles']['roles']['residual_destination']=dict(scope='runner',path='pcp_manager',
            adapters=['pcp_restore'],reader='pcp.restore_hidden_states')
        doc['readers']['read_attention_residual']='pcp.restore_hidden_states'
        self.choose(doc)
        self.assertEqual(worker.scope(),(c.PCP_NAME,))
        rows=commands.records(service_export_names())
        self.assertEqual([r['public'] for r in rows],['pcp.restore_padding'])
        axes=pc(1,1,False)
        with self.assertRaises(ValueError):topology.pin(axes)
        axes.prefill_context_parallel_size=2
        topology.pin(axes)
        doc=model.builtin('q4',revision=2)
        doc['layer_roles']['roles']['head_reduction']=dict(scope='decoder',family='decoder',path='mlp',
            adapters=['router_reduction'],reader='router._compute_routing')
        doc['readers']['gather_vocab_shards']='router._compute_routing'
        self.choose(doc)
        self.assertEqual(c.describe(c.ORDER_NAME,'q4')['consumer'],'router._compute_routing')
        self.assertEqual(len(commands.records(service_export_names())),41)

    def test_language_ledger_has_no_visual_shortcuts(self):
        self.full['layer_roles']['roles']['image_patches']=dict(status='not_applicable',reason='LANGUAGE_ONLY')
        self.choose(self.full)
        rows=commands.records(service_export_names())
        self.assertEqual(len(rows),38)
        self.assertFalse({r['internal'] for r in rows}.intersection(c.PATCH_NAMES))
        self.assertIn(c.QUERY_TILING,{r['internal'] for r in rows})
        with self.assertRaisesRegex(ValueError,'PRECISION_LEDGER'):
            c.check_precision_ledger(rows[1:],revision=2,unavailable=(c.PAGE_TILING,*c.PATCH_NAMES))

    def test_all_four_use_one_resolver(self):
        for profile, count in [('q4',41), ('muse15_w8a8',37), ('muse15_bf16',28), ('v41',42)]:
            with self.subTest(profile=profile):
                doc = json.loads((ROOT/(profile+'.model.json')).read_bytes())
                release = self.choose(doc)
                rules = release.native_document['layer_roles']['roles']
                self.assertEqual(set(rules), {r.key for r in c.ROLES})
                rows = commands.records(service_export_names())
                self.assertEqual(len(rows), count)
                for row in rows:
                    role = c.CONTRACTS[row['internal']].role
                    rule = rules[role.key]
                    paths = adapters.points(doc, role)
                    self.assertTrue(paths)
                    edge = BranchSpec(role.key, rule, tuple((p,rule['path']) for p in paths),
                                      (rule['reader'],))
                    plan = CompositePlan.resolve(row['internal'], dict(rank=0,boot='a',replica={'run':'b'}),
                        (edge,edge), NS(method='describe',roles=(role.key,)))
                    self.assertEqual(plan.branches, (edge,))
                    for entry in ('registry','dcat'):
                        self.assertNotIn('--allow-restart', row[entry]['enable'])

    def test_joint_label_and_sampling(self):
        self.assertEqual(self.full, model.builtin('v41',revision=2))
        self.full['profile'] = 'arbitrary'
        self.choose(self.full)
        self.assertTrue(worker.v41())
        self.assertEqual(sw.deployment_key(), 'v41')
        rows = commands.records(service_export_names())
        self.assertEqual([r['public'] for r in rows if r['role']=='sampler'], ['sampling.exponential_noise'])

    def test_joint_reject_relabelled_reader(self):
        self.full['layer_roles']['roles']['sampler']['adapters'] = ['unregistered_override']
        self.reject(self.full)

    def test_joint_reject_unbound_role(self):
        self.full['layer_roles']['roles'].pop('main_cache')
        self.reject(self.full)

    def test_projected_layers(self):
        doc = joint.project(self.full, FOUR, ARTIFACTS)
        self.choose(doc)
        self.assertEqual(doc['projection']['geometry']['compress_ratios'], [0,2,1,1])
        self.assertEqual(doc['projection']['geometry']['candidate_source_layer_id'], 2)
        self.assertEqual(doc['projection']['geometry']['kv_source_layer_ids'], [1,2])
        self.assertEqual(adapters.points(doc,c.PATCH), ())
        self.assertEqual(len(adapters.points(doc,c.MAIN_CACHE)), 4)
        self.assertEqual(self.full['projection']['geometry']['num_hidden_layers'], 40)

    def test_incomplete_or_reordered_projection_is_not_admitted(self):
        for ids in ([2,0,20,21],[0,2,20],[0,2,21],[0,2,20,20,21],[0,2,20,21,40]):
            with self.assertRaises(ValueError):
                joint.project(self.full,ids,ARTIFACTS)
        for meta in ({}, {'config.json':'a'*64}, dict(ARTIFACTS, extra='a'*64)):
            with self.assertRaises(ValueError):
                joint.project(self.full, FOUR, meta)

    def test_modified_fixture_not_admitted(self):
        doc = joint.project(self.full, FOUR, ARTIFACTS)
        for key in ('compress_ratios','kv_source_layer_ids','index_source_layer_ids'):
            drift = deepcopy(doc)
            drift['projection']['geometry'][key].reverse()
            self.reject(drift)
        doc['layer_roles']['roles']['image_patches'] = self.full['layer_roles']['roles']['image_patches']
        self.reject(doc)

    def test_ep_uses_two_engines_in_the_same_config(self):
        self.choose(model.builtin('q4', revision=2))
        topology.pin(pc(2,1,True))
        self.assertFalse(worker.combined())
        self.assertFalse(worker.single_engine())
        self.assertEqual(sw.deployment_key(), 'q4')
        self.assertTrue({WEIGHT_NAME, c.ROUTING_NAME, c.OVERFLOW_NAME} <= set(worker.scope()))
        self.assertIn(c.TP_NAME,worker.scope())
        self.assertIsNone(worker.selected_route(c.ROUTING_NAME))
        topology.pin(pc(2,1,True))
        with self.assertRaisesRegex(ValueError,'PARALLEL_DRIFT'):
            topology.pin(pc(1,2,False))

    def test_no_implicit_expert_parallel(self):
        self.choose(model.builtin('q4', revision=2))
        for axes in (pc(2,3,False),pc(3,2,True),pc(0,1,True),pc(2,1,1)):
            with self.assertRaises(ValueError):
                topology.pin(axes)
        topology.pin(pc(1,2,False))
        self.assertFalse(worker.single_engine())
        self.assertFalse(worker.combined())
        self.assertEqual(len(worker.scope()), 41)

    def test_packed_footprint_is_never_a_writer(self):
        block = NS(w13_weight=torch.empty(8,1025,1024,dtype=torch.int32),
                   w2_weight=torch.empty(4,1024,1024,dtype=torch.int32))
        result = topology.expert_budget([NS(path='experts',module=block)])
        self.assertEqual(result['budget']['resident_bytes'], (8*1025+4*1024)*1024*4)
        self.assertEqual(result['budget']['recovery'],'RESTART_REQUIRED')
        self.assertNotIn('witness',result)
        self.assertFalse(result['executable'])
        block.w2_weight=block.w13_weight
        with self.assertRaisesRegex(ValueError, 'EXPERT_BUDGET'):
            topology.expert_budget([NS(path='experts',module=block)])
        block.w2_weight=torch.empty(2,2,2)
        with self.assertRaisesRegex(ValueError, 'EXPERT_PACKED_STORAGE'):
            topology.expert_budget([NS(path='experts',module=block)])

    def test_two_moe_roles_do_not_share_an_idle_binding(self):
        from fault_injection.b3.bindings.single import same_site
        target, adapter = object(), object()
        bound = NS(target=target, adapter=adapter, role=c.OVERFLOW)
        self.assertTrue(same_site(bound, target, adapter, c.OVERFLOW))
        self.assertFalse(same_site(bound, target, adapter, c.ROUTING))
        self.assertFalse(same_site(bound, target, object(), c.OVERFLOW))
        self.assertFalse(same_site(None, target, adapter, c.ROUTING))

    def test_head_grant_survives_only_real_in_place_rollback(self):
        from fault_injection.b3.bindings.single import head_authority
        from fault_injection.b3.service_reduction import TransientHead as reader
        w = torch.arange(64,dtype=torch.bfloat16).reshape(8,8)
        head = NS(weight=w)
        def witness():
            return head_authority(head,reader,reader.operands(head))
        before = witness()
        version = w._version
        original = w[1].clone()
        w[1].zero_()
        self.assertNotEqual(before,witness())
        w[1].copy_(original)
        self.assertGreater(w._version,version)
        self.assertEqual(before,witness())
        head.weight=w.clone()
        self.assertNotEqual(before,witness())

    def test_head_grant_rechecks_view_and_inflight_version(self):
        from fault_injection.b3.bindings.single import head_authority
        from fault_injection.b3.service_reduction import TransientHead as reader
        head=NS(weight=torch.ones((16,2),dtype=torch.bfloat16))
        stale=reader.operands(head)
        head.weight.mul_(1)
        with self.assertRaisesRegex(ValueError,'HEAD_WITNESS_DRIFT'):
            head_authority(head,reader,stale)
        head.weight=head.weight.T
        with self.assertRaisesRegex(ValueError,'HEAD_WITNESS_LAYOUT'):
            head_authority(head,reader,reader.operands(head))

    def test_joint_cache_install_pins_resolved_variant(self):
        from dataclasses import replace
        from fault_injection.b3.bindings.single import Policy
        from fault_injection.b3.service_v41_cache import V41Cache, cache_contract
        policy = Policy(c.MAIN_CACHE, 'site', 'proof', 'release_private')
        checked = set()
        for name, spec in sw.RECIPES.items():
            if c.CONTRACTS[name].role is not c.MAIN_CACHE:
                continue
            checked.add(spec.mode)
            live = V41Cache.__new__(V41Cache)
            live.spec = cache_contract(spec)
            live.pins = [(object(), 'forward')]
            self.assertEqual(live.spec, c.model_contract(spec, 'v41'))
            self.assertIsNot(live.spec, spec)
            key = ('service', 'owner', 1, name)
            binding = NS(adapter=V41Cache, key=key, live=live, matches=lambda: True)
            session = NS(binding=binding, name=name)
            policy.installed(session, key, 'op')
            for other in (spec, replace(live.spec), cache_contract(replace(spec))):
                live.spec = other
                with self.assertRaisesRegex(ValueError, 'NATIVE_INSTALL'):
                    policy.installed(session, key, 'op')
            binding.adapter = object()
            live.spec = spec
            policy.installed(session, key, 'op')
            live.spec = cache_contract(spec)
            with self.assertRaisesRegex(ValueError, 'NATIVE_INSTALL'):
                policy.installed(session, key, 'op')
        self.assertTrue({'key_post_int4','misdirect_kv','tail_column'} <= checked)

    def test_projection_branch_follows_reader_and_partition(self):
        choose = adapters.projection_branch
        index = dict(adapters=['index_query'])
        qkv = dict(adapters=['separate_qkv','fused_indexer'])
        packed = NS(output_partition_sizes=[4096,256,256,640])
        self.assertEqual('index_query',choose(index,NS(role='index_query'),object()))
        self.assertEqual('fused_indexer',choose(qkv,NS(role='qkv'),packed))
        self.assertEqual('separate_qkv',choose(qkv,NS(role='qkv'),NS(output_partition_sizes=[4608])))
        with self.assertRaisesRegex(ValueError,'BRANCH_NOT_DECLARED'):
            choose(index,NS(role='qkv'),packed)
        with self.assertRaisesRegex(ValueError,'BRANCH_NOT_DECLARED'):
            choose(qkv,NS(role='index_query'),packed)
        with self.assertRaisesRegex(ValueError,'PROJECTION_READER_UNAVAILABLE'):
            choose(qkv,NS(role='unknown'),packed)


class ReaderEdges(unittest.TestCase):
    def test_pcp_private_padded_restore(self):
        from fault_injection.b3.bindings.pcp import redirect
        x=torch.arange(24,dtype=torch.bfloat16).view(6,4)
        orig=x.clone()
        mask=torch.tensor([False,False,False,False,False,True])
        idx=torch.tensor([0,3,1,4,2,0])
        private,rows,pad=redirect(idx,mask,x,5)
        self.assertEqual(pad,5)
        self.assertEqual(private.tolist(),[0,3,1,4,5,0])
        self.assertTrue(torch.equal(x,orig) and torch.equal(rows[:5],x[:5]))
        self.assertTrue(torch.equal(rows[private[4]],torch.zeros_like(x[0])))
        self.assertIsNone(redirect(idx,mask&False,x,5))
        for end in (5,6,-1,3):
            idx[4]=end
            with self.assertRaisesRegex(ValueError,'RESTORE_INDEX'):
                redirect(idx,mask,x,5)

    def test_pcp_moe_global_bitmap_is_not_gathered_again(self):
        from fault_injection.b3.bindings.pcp import padding_mask
        mask = torch.tensor([False,False,True,False,False,False])
        x, source = padding_mask(mask,3,6,None)
        self.assertIs(x,mask)
        self.assertEqual(source,'global')
        y, source = padding_mask(mask[:3],3,6,lambda part,dim: torch.cat([part,mask[3:].int()],dim))
        self.assertTrue(torch.equal(x,y))
        self.assertEqual(source,'local')
        for invalid in (mask.float(),mask[1:],mask.reshape(2,3)):
            with self.assertRaisesRegex(ValueError,'PCP_PADDING_LAYOUT'):
                padding_mask(invalid,3,6,None)
        with self.assertRaisesRegex(ValueError,'PCP_PADDING_GROUP'):
            padding_mask(mask[:3],3,6,lambda part,dim: part)

    def test_ordered_router(self):
        from fault_injection.b3.bindings.router import reverse
        from fault_injection.b3.quant_squeeze import Span
        torch.manual_seed(987)
        x=torch.randn(6,64).bfloat16()
        w=torch.randn(8,64)
        scores=x.float()@w.T
        native=scores.clone()
        intervals=[Span('r',0,5)]
        out,m=reverse(x,w,scores,intervals,32,2)
        self.assertGreater(m['order_delta'],0)
        from fault_injection.b3.service_moe_call import DispatchProof
        proof=DispatchProof()
        plan=NS(valid=list(range(5)),logical=[(1,2)]*5,local_start=0,local_end=8,mapping=())
        for _ in range(2):
            proof.record(dict(plan=plan,metrics=m),False)
        result=proof.snapshot()['reduction']
        self.assertEqual(result['valid_rows'],10)
        self.assertEqual(result['order_delta'],2*m['order_delta'])
        with self.assertRaisesRegex(ValueError,'MOE_ROUTER_REDUCTION'):
            proof.record(dict(plan=plan,metrics=dict(m,k_segments=16)),False)
        self.assertTrue(torch.equal(native,scores) and torch.equal(out[-1],native[-1]))
        self.assertNotEqual(out.data_ptr(),native.data_ptr())
        with self.assertRaisesRegex(ValueError,'ROUTER_PRODUCT_LAYOUT'):
            reverse(x,w,scores,intervals,3,2)

    def test_paged_write_restore_and_failures(self):
        from fault_injection.b3.bindings.paged import changes,temporary,same
        torch.manual_seed(409)
        k,v=torch.randn(2,2,16,1,128).bfloat16().unbind()
        a,b=k.clone(),v.clone()
        for mode,gain in [('tail_column',32),('key_post_int4',16),('misdirect_kv',1)]:
            with self.assertRaisesRegex(RuntimeError,'reader failed'):
                with temporary(changes(mode,gain,k,v,1,9)) as changed:
                    self.assertTrue(changed)
                    if mode=='tail_column':
                        self.assertTrue(same(a,k) and same(b[1,9,:,:96],v[1,9,:,:96]))
                        self.assertFalse(v[1,9,:,-32:].any())
                    elif mode=='misdirect_kv':
                        self.assertTrue(same(a[1,9],k[1,8]) and same(b[1,7],v[1,9]))
                    else:
                        self.assertTrue(same(v,b))
                        self.assertLessEqual(k[1,9].unique().numel(),16)
                    raise RuntimeError('reader failed')
            self.assertTrue(same(k,a) and same(v,b))
        with self.assertRaises(ValueError):
            changes('misdirect_kv',1,k,v,1,1)
        with self.assertRaisesRegex(ValueError,'CONSUMER_WRITE'):
            with temporary(changes('tail_column',32,k,v,1,9)):
                v[1,9].fill_(7)
        self.assertTrue(same(v,b))

    def test_paged_visibility_and_copy_groups(self):
        from fault_injection.b3.bindings.paged import addresses,proxy,head_copies,gather
        from fault_injection.b3.bindings.declarations import kv_partition
        table=torch.tensor([-1,1,3])
        first,ids=addresses(table,35,16,4,50,7)
        self.assertEqual((first,ids),(27,[1,3]))
        with self.assertRaisesRegex(ValueError,'PAGED_BLOCKS'):
            addresses(table,35,16,4,50,None)
        with self.assertRaisesRegex(ValueError,'PAGED_SLOT'):
            addresses(table,35,16,4,51,7)
        k=torch.zeros(4,16,1,128)
        v=torch.ones_like(k)
        v[0].fill_(100)
        v[3,3:].fill_(100)
        for tp in (2,4):
            part=kv_partition(32,2,tp,0)
            head_copies(['k','k','v','v'],part)
            if tp==4:
                with self.assertRaisesRegex(ValueError,'REPLICA_BYTES'):
                    head_copies(['a','b','v','v'],part)
                with self.assertRaisesRegex(ValueError,'QKV_PARAMETER_REPLICA_BYTES'):
                    head_copies(['a','a','v','z'],part)
            q=torch.ones(part['q'],128)
            normal,out=proxy(q,gather(k,ids,first,35),gather(v,ids,first,35),0.08,4)
            self.assertTrue(torch.equal(normal,q))
            self.assertTrue(torch.allclose(out,q*(2/3)))

    def test_replica_metadata_is_not_part_of_admission(self):
        import asyncio
        from unittest.mock import AsyncMock
        from dcatpfi_tools import service_replicas as replicas
        peers=[dict(rank=i,boot=str(i),roles={'norm':{}},operations={},prefix=True,
                    metadata={'config.json': str(i)*64}, metadata_audit={'config.json':state})
               for i,state in enumerate(('matched','diff'))]
        rows={i:[dict(rank=i,identity=peer)] for i,peer in enumerate(peers)}
        def start():
            subject=NS(groups=None,front={},_collect=AsyncMock(return_value=rows))
            with patch.object(replicas,'verify_identity',return_value={0:[0],1:[1]}), \
                    patch.object(sw,'software',return_value={'sha256':'a'*64}):
                asyncio.run(replicas.ReplicaDiscovery.start(subject))
            return subject
        self.assertEqual(start().identity,peers)
        peers[1]['roles']={}
        with self.assertRaisesRegex(ValueError,'DECLARATION_DRIFT'):
            start()

    def test_metadata_evidence(self):
        from fault_injection.b3.service_projection_binding import metadata_audit,metadata_observed
        with TemporaryDirectory() as d:
            name='config.json'
            (Path(d)/name).write_bytes(b'{}')
            reference={name:sha256(b'{}').hexdigest(),'quant_model_description.json':'b'*64}
            self.assertEqual(metadata_audit(reference,metadata_observed(d,reference)),
                             {name:'matched','quant_model_description.json':'missing'})
            (Path(d)/name).write_bytes(b'{"max_position_embeddings":42}')
            self.assertEqual(metadata_audit(reference,metadata_observed(d,reference))[name],'diff')
