"""Native precision contracts tested without a private vLLM import or NPU."""
import asyncio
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

from fault_injection.b3 import service_model_manifest as model, service_projection_plan as plans
from fault_injection.b3 import service_catalogue as c, service_projection_binding as binding
from fault_injection.b3.bindings import config, adapters, combine, qsa, single
from fault_injection.b3.bindings.operators import resolve_operator
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_persistent_spec import WEIGHT_NAME, SCALE_NAME
from fault_injection.b3.service_projection import PersistentOperands, PROJECTIONS
from fault_injection.b3.service_snapshot_budget import Region, OBJECT
from fault_injection.b3.service_sampling_site import categorical_binding
from dcatpfi_tools import service_paired_commands as export
from dcatpfi_tools.b3_public_names import service_export_names


class Native(unittest.TestCase):
    def setUp(self):
        from test_projection_manifest_cli import resource
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.addCleanup(model._pin.cache_clear)
        self.addCleanup(config._load.cache_clear)
        self.addCleanup(plans.bundled.cache_clear)
        model._pin.cache_clear()
        plans.bundled.cache_clear()
        self.enterContext(patch.object(plans, 'checked_resource', side_effect=resource))
        self.enterContext(patch.dict(os.environ))
        for name in tuple(os.environ):
            if name.startswith('DCAT_'):
                del os.environ[name]
        self.doc = model.builtin('q4', revision=2)

    def select(self, doc=None):
        raw = model.encode(doc or self.doc)
        (self.root / 'model.json').write_bytes(raw)
        p = self.root / 'native.json'
        p.write_text(json.dumps(dict(model='model.json', model_sha256=sha256(raw).hexdigest(),
                                     permit=['weight.scale_corruption'])))
        os.environ['DCAT_CONFIG'] = str(p)
        return model.service(check_request=True)

    def test_old_schema_and_reference(self):
        self.assertEqual(model.load_builtin('q4').reference()['revision'], 1)
        self.assertEqual(self.doc['paths']['capabilities'],
                         model.builtin('q4')['paths']['capabilities'])
        self.assertEqual(self.doc['paths']['capabilities']['qkv'], 'qkv')

    def test_native_legacy_plan_is_upgraded_in_memory(self):
        original = model.builtin('q4')
        active = self.select(original)
        self.assertEqual(active.release.document, original)
        self.assertEqual(len(active.roles['roles']), 18)
        self.assertEqual(active.receipt['revision'], 1)
        self.assertEqual(len(export.records(service_export_names())), 35)

    def test_export_follows_measured_sampler(self):
        self.select()
        cfg = config.settings()
        with patch('dcatpfi_tools.service_socket.address', return_value=cfg.socket):
            run = config.begin(cfg)
        self.addCleanup(config.finish, cfg, run)
        for branch in ('exponential_noise', 'categorical', 'kernel_override'):
            (cfg.directory() / 'sampling').write_text(branch, encoding='ascii')
            record, = [r for r in export.records(service_export_names()) if r['role']=='sampler']
            spec = c.SAMPLING_NOISE if branch=='exponential_noise' else c.SAMPLING_COUNTER
            self.assertEqual(record['public'], 'sampling.' + spec.mode)
            self.assertEqual(record['operation']['semantic_version'], spec.version)

    def test_label_only_change_and_all_actions(self):
        self.doc['profile'] = 'custom_q4'
        active = self.select()
        rows = export.records(service_export_names())
        self.assertEqual(active.release.profile, 'custom_q4')
        self.assertEqual(len(rows), 35)
        self.assertEqual(len({i for row in rows for i in row['rows']}), 30)
        self.assertEqual({row['role'] for row in rows}, {r.key for r in c.ROLES})
        for key in ('dcat','registry'):
            self.assertEqual(sum(len(row[key]) for row in rows), 105)
            self.assertFalse(any('--allow-restart' in row[key]['enable'] for row in rows))
        self.assertEqual({r['public'] for r in rows if r['recovery']=='BUDGET_CHECK_REQUIRED'},
                         {'weight.requant_bias', 'weight.scale_corruption'})
        self.assertEqual(c.variant(c.SAMPLING_NAME, 'custom_q4'), c.variant(c.SAMPLING_NAME, 'q4'))
        for role in c.ROLES:
            self.assertTrue(adapters.points(self.doc, role))
            self.assertEqual(role.reader('custom_q4'), active.readers[role.consumer])

    def test_live_role_paths_and_shared_head(self):
        runner = NS(model=NS())
        for role in c.ROLES:
            rule = self.doc['layer_roles']['roles'][role.key]
            for p in adapters.points(self.doc, role):
                owner = runner if rule['scope']=='runner' else runner.model
                for key in p.split('.'):
                    if not hasattr(owner,key):
                        setattr(owner,key,NS())
                    owner = getattr(owner,key)
        roles = adapters.inventory(self.doc, runner)
        self.assertEqual(len(roles),18)
        self.assertEqual({roles[k]['paths'] for k in ('vocabulary','matmul_inputs','head_reduction',
                                                      'projection_output')}, {('language_model.lm_head',)})
        runner.sampler = None
        with self.assertRaisesRegex(ValueError,'MISSING_ROLE'):
            adapters.inventory(self.doc, runner)

    def test_all_renamed_roles_select_only_one_writer(self):
        self.doc['profile'] = 'custom_q4'
        active = self.select()
        runner = NS()
        identity = dict(rank=0, boot='boot', model_release=active.receipt)
        shared_head = object()
        selected = set()
        for row in export.records(service_export_names()):
            name = row['internal']
            role = c.CONTRACTS[name].role
            rule = active.roles['roles'][role.key]
            site = adapters.points(self.doc, role)[0]
            target = shared_head if site.endswith('lm_head') else object()
            binding = NS(role=role, site=site, target=target, runner=runner, generation=0)
            facts = dict(site=site, branch=rule['adapters'][0], witness='w')
            session = single.select(name, binding, identity, facts, 'run')
            self.assertEqual(tuple(session.branches), (role.key,))
            self.assertEqual(session.plan.branches[0].writers, ((id(target),rule['path']),))
            selected.add(role.key)
        self.assertEqual(selected, set(active.roles['roles']))

    def test_cli_restart_is_explicit_on_both_entries(self):
        from dcatpfi_tools import b3_cli, b3_registry
        self.select()
        rows = export.records(service_export_names())
        for row in rows:
            if row['internal'] not in (SCALE_NAME, WEIGHT_NAME):
                continue
            for flags in ([], ['--allow-restart']):
                args = row['registry']['enable'][1:] + flags
                with patch.object(b3_registry, 'cli_main', return_value=0) as entry:
                    self.assertEqual(b3_registry.main(args,names=service_export_names()),0)
                    self.assertEqual(entry.call_args.args[0], row['dcat']['enable'][1:] + flags)
                opts = b3_cli.parse(row['dcat']['enable'][1:] + flags, names=service_export_names())
                opts.name = row['internal']
                def record(action, payload):
                    self.assertEqual(action,'enable')
                    self.assertEqual(payload.get('allow_restart',False),bool(flags))
                    self.assertEqual('allow_restart' in payload,bool(flags))
                    return dict(exit_code=0)
                self.assertEqual(b3_cli.execute(opts,record)['exit_code'],0)

    def test_worker_rejects_shared_cache_and_drafts(self):
        from fault_injection.b3 import service_worker as worker
        self.select()
        profile = worker.PROFILES['q4-tp2']
        ready = dict(ep_enabled=False, tp_size=2, pp=1, dp=1, pcp=1, dcp=1, eager=True,
                     dbo=False, lora=False, external_kv=False, speculative=False)
        for k, code in (('external_kv','CACHE_RECLAMATION'),('speculative','ROW_MAPPING'),
                        ('eager','RUNNER_EAGER')):
            cfg = dict(ready, **{k:not ready[k]})
            with patch.object(worker, 'deployment', return_value=cfg), \
                 patch.object(worker, 'identify', return_value=profile.model), \
                 self.assertRaisesRegex(ValueError, code):
                worker.trial_checks(None,profile,WEIGHT_NAME,None,object(),dict(runtime=cfg),{})

    def test_no_partial_or_foreign_callback(self):
        for fault in ('missing','scope','adapter','reader','identity','geometry'):
            doc = deepcopy(self.doc)
            roles = doc['layer_roles']['roles']
            if fault=='missing':
                del roles['sampler']
            elif fault=='scope':
                roles['sampler']['scope']='model'
            elif fault=='adapter':
                roles['norm']['adapters']=['untrusted.module']
            elif fault=='reader':
                roles['matmul_inputs']['path']='language_model.model'
            elif fault=='identity':
                doc['identity'][0]['architecture']='bad.path'
            else:
                doc['projection']['geometry']['hidden_size']+=1
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                model._validate(doc,doc['profile'])

    def test_digest_not_optional(self):
        self.select()
        model._pin.cache_clear()
        (self.root/'model.json').write_bytes(model.encode(self.doc)+b' ')
        with self.assertRaisesRegex(ValueError,'DIGEST'):
            model.service()

    def test_metadata_only_unlocks_configuration(self):
        ref = {k:sha256(b'{}').hexdigest() for k in ('config.json','quant_model_description.json')}
        for k in ref:
            (self.root/k).write_bytes(b'{}')
        (self.root/'config.json').write_bytes(b'{ }')
        self.assertNotEqual(binding.artifacts(self.root,ref,audit_config=True),ref)
        with self.assertRaisesRegex(ValueError,'METADATA_DRIFT'):
            binding.artifacts(self.root,ref)
        (self.root/'quant_model_description.json').write_bytes(b'{ }')
        with self.assertRaisesRegex(ValueError,'METADATA_DRIFT'):
            binding.artifacts(self.root,ref,audit_config=True)

    def test_lazy_alias_permit_only_after_unanimous_cold_then_warm(self):
        self.select()
        from dataclasses import replace
        from fault_injection.b3.service_admission import permit
        cfg = replace(config.settings(), permit=('attention.alias_write_loss',))
        with patch('dcatpfi_tools.service_socket.address', return_value=cfg.socket):
            run = config.begin(cfg)
        self.addCleanup(config.finish, cfg, run)
        boots = {'0':'a', '1':'b'}
        rows = [dict(rank=int(k), boot=v, sites={c.ALIAS_NAME:dict(
                reason='ValueError ALIAS_LAUNCHER_NOT_LOADED')}) for k,v in boots.items()]
        config.publish(cfg, NS(boots=boots), rows, [c.ALIAS_NAME])
        self.addCleanup((cfg.directory()/'permit.json').chmod, 0o600)
        self.assertFalse(config.complete_deferred(cfg, boots, rows))
        for row in rows:
            row['sites'][c.ALIAS_NAME].update(witness=str(row['rank']),
                                               reason='ValueError SERVICE_TRIAL_TARGET')
        self.assertFalse(config.complete_deferred(cfg, {'0':'new', '1':'b'}, rows))
        self.assertTrue(config.complete_deferred(cfg, boots, rows))
        self.addCleanup((cfg.directory()/'alias.json').chmod, 0o600)
        self.assertFalse(config.complete_deferred(cfg, boots, rows))
        self.assertTrue(permit(c.ALIAS_NAME, '1', 1, [0,1], boots))
        with self.assertRaisesRegex(ValueError, 'TRIAL_TARGET'):
            permit(c.ALIAS_NAME, '0', 1, [0,1], boots)

    def test_boot_permit_all_ranks_and_ttl(self):
        self.select()
        cfg = config.settings()
        # Windows cannot host vLLM. Only the socket ownership syscall is substituted.
        with patch('dcatpfi_tools.service_socket.address',return_value=cfg.socket):
            epoch = config.begin(cfg)
            with self.assertRaises(FileExistsError):
                config.begin(cfg)
        folder = cfg.directory()
        boots = {'0':'a','1':'b'}
        records = [dict(rank=k,sites={SCALE_NAME:dict(witness=str(k),reason='ValueError SERVICE_READ_ONLY')})
                   for k in [0,1]]
        config.publish(cfg,NS(boots=boots),records,[SCALE_NAME])
        file = folder/'permit.json'
        self.addCleanup(file.chmod,0o600)
        from fault_injection.b3.service_admission import permit
        self.assertEqual(permit(SCALE_NAME,'0',0,[0,1],boots),sha256(file.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError,'GROUP'):
            permit(SCALE_NAME,'0',0,[0,1],{'0':'a','1':'replaced'})
        with patch('time.time',return_value=json.loads(file.read_bytes())['expires']+5):
            with self.assertRaisesRegex(ValueError,'SCOPE'):
                permit(SCALE_NAME,'0',0,[0,1],boots)
        config.finish(cfg,epoch)
        self.assertFalse(cfg.current.exists())

    def test_no_header_and_no_additional_config(self):
        from dcatpfi_tools.service_dedicated import validate
        from dcatpfi_tools.service_dedicated_gate import Middleware, ENTRY
        self.select()
        args = NS(host='0.0.0.0',port=39519,tensor_parallel_size=2,data_parallel_size=1,
                  load_format='auto',middleware=[ENTRY],enforce_eager=True,enable_expert_parallel=False,
                  worker_extension_cls='dcatpfi_tools.service_dedicated_worker.DedicatedWorker')
        with patch('dcatpfi_tools.service_dedicated.verified_stack',return_value={}):
            validate(args)
            args.enable_expert_parallel=True
            validate(args)
            args.enforce_eager=False
            with self.assertRaises(ValueError):
                validate(args)
        events=[]
        async def send(msg):
            events.append(msg)
        async def app(scope,receive,send):
            await send(dict(type='http.response.start',status=200))
            await send(dict(type='http.response.body',body=b'ok'))
        middleware = Middleware(app)
        middleware.gate=NS(root=self.root,epoch='a',failed=False,quarantined=False,
                           accepted=0,completed=0,inflight=0,check_ingress=None)
        (self.root/'open').write_text('{"run":"a"}')
        from contextlib import nullcontext
        with patch('dcatpfi_tools.service_dedicated_gate.lease',return_value=nullcontext(True)):
            for route in ('/v1/chat/completions','/v1/completions'):
                asyncio.run(middleware(dict(type='http',path=route,method='POST',headers=[]),None,send))
        self.assertEqual(middleware.gate.completed,2)


class Boundary(unittest.TestCase):
    def test_qsa_fourth_partition(self):
        cfg = NS(num_attention_heads=16,num_key_value_heads=2,head_dim=256,indexer_n_heads=4,
                 indexer_kv_heads=1,indexer_head_dim=128,hidden_size=2048)
        proj = NS(tp_size=2,num_kv_head_replicas=1,output_partition_sizes=[4096,256,256,640],
                  weight=NS(shape=(2048,5248)),weight_scale=NS(shape=(5248,)))
        owner=NS(qkv_proj=proj,main_qkv_size=4608,index_qk_size=640,
                 indexer=NS(index_qk_proj=None),fuse_indexer_projection=True)
        self.assertEqual(qsa.geometry(owner,proj,cfg,2),(4096,256,256,640))
        proj.output_partition_sizes[-1]=320
        with self.assertRaisesRegex(ValueError,'QSA_FUSED_LAYOUT'):
            qsa.geometry(owner,proj,cfg,2)

    def test_sibling_unchanged(self):
        original = torch.arange(5248).view(1,-1)
        for index in (True,False):
            actual=qsa.replace_columns(original,-original,(4608,640),index=index)
            start=4608 if index else 0
            stop=5248 if index else 4608
            expected=original.clone()
            expected[:,start:stop].neg_()
            self.assertTrue(torch.equal(actual,expected))
            self.assertNotEqual(actual.data_ptr(),original.data_ptr())
        with self.assertRaisesRegex(ValueError,'QSA_FUSED_INDEX_SLICE'):
            qsa.JointProjection.attach(NS(spec=NS(mode='previous_scale')))

    def test_readonly_operator_and_reject_wrong_schema(self):
        packet = torch.ops.aten.linear
        op = packet.default
        wrapper = lambda *a: packet(*a)
        for target in (packet,op):
            self.assertIs(resolve_operator(target,'aten::linear'),op)
        self.assertIs(resolve_operator(wrapper,'aten::linear',reviewed=[(wrapper,packet)]),op)
        self.assertFalse(hasattr(wrapper,'default'))
        with self.assertRaisesRegex(ValueError,'OPERATOR_IDENTITY'):
            resolve_operator(wrapper,'aten::linear')
        with self.assertRaisesRegex(ValueError,'OPERATOR_IDENTITY'):
            resolve_operator(torch.ops.aten.mm,'aten::linear')

    def test_msprobe_transparent_packet(self):
        cls=type('Wrapper',(),{'__module__':'msprobe.pytorch','__call__':lambda self:None})
        obj=cls()
        obj.original_func=torch.ops.aten.linear
        self.assertIs(resolve_operator(obj,'aten::linear'),torch.ops.aten.linear.default)
        self.assertFalse(hasattr(obj,'default'))

    def test_direct_module_path_and_legacy_top_p(self):
        import sys
        from fault_injection.b3 import service_sampling_site as site
        fn = lambda: None
        api, old = NS(gumbel_sample=fn), NS(categorical_sample=fn)
        with patch.dict(sys.modules, {site._DIRECT:old,site._CDF:NS(categorical_sample=lambda:None)}):
            self.assertIs(site.categorical_module(api), old)
            api.gumbel_sample = lambda: None
            with self.assertRaisesRegex(ValueError,'CDF_OWNER'):
                site.categorical_module(api)
        site.random_signature(lambda processed_logits,expanded_idx_mapping,idx_mapping_np,
                              pos,top_k,top_p,use_fused_sampler:None)
        with self.assertRaisesRegex(ValueError, 'TEXT_CALL'):
            site.random_signature(lambda processed_logits,expanded_idx_mapping,idx_mapping_np,
                                  pos,top_k,top_p,unsafe:None)

    def test_direct_and_kernel_override(self):
        def cat(logits, expanded_idx_mapping, temperature, seed, pos, apply_temperature, is_drafting):
            pass
        k='vllm.v1.worker.gpu.sample.gumbel.gumbel_sample'
        lib=NS(categorical_sample=cat,_categorical_sample_main=cat)
        api=NS(gumbel_sample=cat)
        self.assertEqual(categorical_binding(api,lib)[0],'categorical')
        class Kernel:
            pass
        api.gumbel_sample=Kernel()
        api.gumbel_sample._impl=cat
        dispatcher=NS(KernelOverride=Kernel,_registry={k:(None,cat)})
        registry=NS(TRITON_KERNEL_OVERRIDES={k:cat})
        kind,original,live=categorical_binding(api,lib,dispatcher,registry)
        self.assertEqual(kind,'kernel_override')
        self.assertIs(live(),original)
        api.gumbel_sample._impl=None
        self.assertIsNone(live())
        with self.assertRaisesRegex(ValueError,'SAMPLER_CDF_OVERRIDE'):
            categorical_binding(api,lib,dispatcher,registry)
        api.gumbel_sample=lib.categorical_sample=lambda *a,**kw:None
        with self.assertRaisesRegex(ValueError,'SAMPLER_CDF_SIGNATURE'):
            categorical_binding(api,lib)

    def test_persistent_both_precisions_restore(self):
        module=NS(weight=torch.tensor([[-128,0,1,127]],dtype=torch.int8),
                  weight_scale=torch.tensor([1,2,3,4],dtype=torch.bfloat16))
        module.weight_scale_fp32=module.weight_scale.float()
        for name in (WEIGHT_NAME,SCALE_NAME):
            mode=PROJECTIONS[name].mode
            receipt=single.budget(module,mode)
            self.assertEqual(receipt['recovery'],'BOUNDED_SNAPSHOT')
            lease=PersistentOperands(module,PROJECTIONS[name])
            before={k:v.view(torch.uint8).clone() for k,v in lease.operands().items()}
            lease.install()
            self.assertEqual(len(lease.changes),2 if name==SCALE_NAME else 1)
            self.assertTrue(all(lease.changed))
            lease.restore()
            for k,t in lease.operands().items():
                self.assertTrue(torch.equal(t.view(torch.uint8),before[k]))
        del module.weight_scale_fp32
        with self.assertRaisesRegex(ValueError,'QMM_SCALE_FP32'):
            single.budget(module,'weight_scale')

    def test_explicit_restart_and_alias(self):
        size=OBJECT['weight']+1
        row=Region('large',1,size,'int8','weight',backing=size)
        report=single.policy_for('weight',[row])
        with self.assertRaisesRegex(ValueError,'^RESTART_AUTHORIZATION_REQUIRED$'):
            single.authorize([dict(budget=report)],False)
        self.assertEqual(single.authorize([dict(budget=report)],True),'RESTART_REQUIRED')
        with self.assertRaisesRegex(ValueError,'PERSISTENT_PHYSICAL_SCOPE'):
            single.policy_for('weight',[row,Region('other',1,size,'int8','weight',backing=size)])

    def test_terminal_policy_has_no_undo_or_resume(self):
        from fault_injection.b3.bindings.restart import RestartOperands
        module = NS(weight=torch.arange(65540).to(torch.int8).view(2, -1),
                    weight_scale=torch.tensor([1, 2, 3, 4], dtype=torch.bfloat16))
        module.weight_scale_fp32 = module.weight_scale.float()
        from unittest.mock import patch
        for name in (WEIGHT_NAME, SCALE_NAME):
            op = PROJECTIONS[name]
            with patch.dict(OBJECT, {op.mode: 2}):
                with self.assertRaisesRegex(ValueError, 'AUTHORIZATION_REQUIRED'):
                    RestartOperands(module, op, authorized=False)
                lease = RestartOperands(module, op, authorized=True)
                lease.install()
                self.assertTrue(lease.started and all(lease.changed))
                self.assertFalse(lease.changes)
                lease.verify()
                with self.assertRaisesRegex(RuntimeError, 'RESTART_REQUIRED'):
                    lease.restore()
        self.assertTrue(torch.equal(module.weight_scale_fp32, module.weight_scale.float()))
        module.weight_scale_fp32[0] = 0
        with self.assertRaisesRegex(ValueError, 'PERSISTENT_DRIFT'):
            lease.verify()

    def route(self,branch):
        ids=torch.tensor([[0],[0],[0],[1]],dtype=torch.int32)
        w=torch.ones(4,1)
        req=NS(topk_ids=ids,topk_weights=w,routing=NS(expert_map=torch.arange(4)))
        md=NS(topk_ids=ids,topk_weights=w,expert_map=req.routing.expert_map,
              reversed_local_input_permutation_mapping=torch.arange(4),hidden_shape_before_permute=(4,2))
        plan=combine.source_plan(branch,ids,req,md,[Span('r',0,4)],4,w.clone())
        return dict(plan=plan,md=md,expert_result=torch.ones(4,2)),req

    def test_alltoall_inverse(self):
        step,req=self.route('all_to_all_v')
        spec=c.CONTRACTS[c.OVERFLOW_NAME]
        first=dict(permuted_tokens=step['expert_result'])
        self.assertIs(combine.private_combine('all_to_all_v',step,first,spec),first)
        args=dict(first,probs=req.topk_weights,sorted_indices=torch.arange(4),restore_shape=(4,2))
        private=combine.private_combine('all_to_all_v',step,args,spec)
        self.assertEqual(private['probs'].flatten().tolist(),[1,0,0,1])
        self.assertTrue(args['probs'].all())
        with self.assertRaisesRegex(ValueError,'DUPLICATE'):
            combine.private_combine('all_to_all_v',step,args,spec)

    def test_mc2_mapping_and_fused_gap(self):
        step,req=self.route('mc2')
        spec=c.CONTRACTS[c.OVERFLOW_NAME]
        kwargs=dict(expert_ids=req.topk_ids,expert_scales=req.topk_weights,expand_x=step['expert_result'])
        with self.assertRaisesRegex(ValueError,'MC2_COMBINE_MAPPING_UNPROVEN'):
            combine.private_combine('mc2',step,dict(kwargs,expert_ids=req.topk_ids.clone()),spec)
        private=combine.private_combine('mc2',step,kwargs,spec)
        self.assertEqual(private['expert_scales'].sum().item(),2)
        self.assertTrue(kwargs['expert_scales'].all())
        for label in ('FusedMC2CommImpl','mega_moe'):
            with self.assertRaisesRegex(ValueError,'FUSED_SOURCE_UNEXPOSED'):
                combine.select({},type(label,(),{})())
