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

    def test_manifest_link_is_pinned_to_target_bytes(self):
        self.select()
        target, link = self.root/'model.json', self.root/'model-link.json'
        context = __import__('contextlib').nullcontext()
        try:
            link.symlink_to(target)
        except OSError as exc:
            if getattr(exc,'winerror',None)!=1314:
                raise
            # Windows runners without CreateSymbolicLink privilege.
            resolve = Path.resolve
            context = patch.object(Path,'resolve',lambda p,*a,**kw:
                resolve(target if p==link else p,*a,**kw))
        digest=sha256(target.read_bytes()).hexdigest()
        raw=self.root/'link-config.json'
        raw.write_text(json.dumps(dict(model=link.name,model_sha256=digest)))
        with context:
            self.assertEqual(config._load(raw).manifest,target)
            self.assertEqual(model.load_external(link,expected_sha256=digest,
                             profile=self.doc['profile']).document,self.doc)
            target.write_bytes(target.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'DIGEST'):
                model.load_external(link,expected_sha256=digest,profile=self.doc['profile'])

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
        self.assertEqual(len(export.records(service_export_names())), 42)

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
        self.assertEqual(len(rows), 42)
        self.assertEqual(len({i for row in rows for i in row['rows']}), 32)
        self.assertEqual({row['role'] for row in rows}, {r.key for r in c.ROLES})
        for key in ('dcat','registry'):
            self.assertEqual(sum(len(row[key]) for row in rows), 126)
            self.assertFalse(any('--allow-restart' in row[key]['enable'] for row in rows))
        self.assertEqual({r['public'] for r in rows if r['recovery']=='NATIVE_RELOAD'},
                         {'weight.requant_bias','weight.scale_corruption','lm_head.vocabulary_collapse'})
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

    def test_catalogue_completes_warm_alias_without_activation(self):
        self.select()
        from dataclasses import replace
        from unittest.mock import AsyncMock
        from dcatpfi_tools import service_control as control
        cfg = replace(config.settings(), permit=('attention.alias_write_loss',))
        with patch('dcatpfi_tools.service_socket.address', return_value=cfg.socket):
            epoch = config.begin(cfg)
        self.addCleanup(config.finish, cfg, epoch)
        boots = {'0':'a', '1':'b'}
        name = c.ALIAS_NAME
        def rows(**site):
            return [dict(ok=True, rank=int(k), boot=v, sites={name:dict(site)}) for k,v in boots.items()]
        cold = rows(reason='ValueError ALIAS_LAUNCHER_NOT_LOADED')
        config.publish(cfg, NS(boots=boots), cold, [name])
        self.addCleanup((cfg.directory()/'permit.json').chmod, 0o600)
        warm = rows(witness='proof', reason='ValueError SERVICE_TRIAL_TARGET')
        rpc = AsyncMock(side_effect=[cold, warm, rows(witness='proof', site='gdn', permit='p')])
        ctl = NS(boots=boots, members=(0,1), rpc=rpc)
        with patch.object(control, 'settings', return_value=cfg):
            self.assertIn('reason', asyncio.run(control.Controller.resolve(ctl, [name]))[name])
            self.assertFalse((cfg.directory()/'alias.json').exists())
            self.assertEqual(asyncio.run(control.Controller.resolve(ctl, [name]))[name]['site'], 'gdn')
        self.addCleanup((cfg.directory()/'alias.json').chmod, 0o600)
        self.assertEqual(rpc.await_count, 3)
        self.assertTrue(all(call.kwargs == dict(names=[name]) for call in rpc.await_args_list))

    def test_export_refresh_only_for_live_permitted_deferred_alias(self):
        from dataclasses import replace
        from dcatpfi_tools import b3_registry
        from unittest.mock import Mock
        self.select()
        cfg = replace(config.settings(), permit=('attention.alias_write_loss',))
        call = Mock(return_value={'exit_code':0})
        with patch.object(config,'settings',return_value=cfg):
            b3_registry._refresh_catalogue(call)
            with patch('dcatpfi_tools.service_socket.address', return_value=cfg.socket):
                epoch = config.begin(cfg)
            self.addCleanup(config.finish, cfg, epoch)
            (cfg.directory()/'cold').touch()
            b3_registry._refresh_catalogue(call)
            cfg.socket.touch()
            self.addCleanup(cfg.socket.unlink)
            with patch.object(config,'settings',return_value=replace(cfg,permit=())):
                b3_registry._refresh_catalogue(call)
            call.assert_not_called()
            b3_registry._refresh_catalogue(call)
            (cfg.directory()/'alias.json').touch()
            b3_registry._refresh_catalogue(call)
            call.assert_called_once_with('list', {})

    def test_cold_inspect_and_enable_are_targeted(self):
        from unittest.mock import AsyncMock, call
        from dcatpfi_tools import service_dedicated as dedicated
        from dataclasses import replace
        self.select()
        cfg = replace(config.settings(), permit=('attention.alias_write_loss',))
        with patch('dcatpfi_tools.service_socket.address', return_value=cfg.socket):
            epoch = config.begin(cfg)
        self.addCleanup(config.finish, cfg, epoch)
        (cfg.directory()/'cold').touch()
        a = [c.ALIAS_NAME]
        resolve = AsyncMock(return_value={a[0]:{}})
        ctl = object.__new__(dedicated.PairedControl)
        ctl.current, ctl.single, ctl.d = None, True, NS(resolve=resolve)
        with patch.object(dedicated,'scope',return_value=a), patch.object(dedicated,'producers',return_value=False), \
                patch.object(dedicated,'settings',return_value=cfg) as settings:
            asyncio.run(ctl.catalogue_sites(a))
            asyncio.run(ctl.catalogue_sites(a, targeted=True))
            asyncio.run(ctl.resolve(a))
            settings.return_value = replace(cfg, permit=())
            asyncio.run(ctl.catalogue_sites(a, targeted=True))
            settings.return_value = cfg
            (cfg.directory()/'alias.json').touch()
            asyncio.run(ctl.resolve(a))
        self.assertEqual(resolve.await_args_list, [call(a), call(a, activate_alias=True),
                         call(a, activate_alias=True), call(a), call(a)])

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

    def test_boot_permit_survives_clock_and_rejects_restarted_worker(self):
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
        self.assertIsNone(json.loads(file.read_bytes())['expires'])
        with patch('time.time',return_value=2**40):
            self.assertEqual(permit(SCALE_NAME,'0',0,[0,1],boots),sha256(file.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError,'GROUP'):
                permit(SCALE_NAME,'0',0,[0,1],{'0':'a','1':'reboot'})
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
    def test_qsa_tp4_two_kv_heads(self):
        cfg = NS(num_attention_heads=16, num_key_value_heads=2, head_dim=256,
                 indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, hidden_size=2048)
        proj = NS(tp_size=4, total_num_kv_heads=2, num_kv_head_replicas=2,
                  output_partition_sizes=[2048, 256, 256, 640],
                  weight=NS(shape=(2048, 3200)), weight_scale=NS(shape=(3200,)))
        owner = NS(qkv_proj=proj, main_qkv_size=2560, index_qk_size=640,
                   indexer=NS(index_qk_proj=None), fuse_indexer_projection=True)
        self.assertEqual(qsa.geometry(owner, proj, cfg, 4), (2048, 256, 256, 640))
        proj.num_kv_head_replicas = 1
        with self.assertRaisesRegex(ValueError, 'QSA_FUSED_LAYOUT'):
            qsa.geometry(owner, proj, cfg, 4)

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
            self.assertEqual(receipt['recovery'],'NATIVE_RELOAD')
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
        self.assertEqual(report['snapshot_bytes'],0)
        for flag in (False,True):
            self.assertEqual(single.authorize([dict(budget=report)],flag),'NATIVE_RELOAD')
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

    def test_declared_dp_expert_group(self):
        from contextlib import ExitStack
        from fault_injection.b3 import service_moe as moe
        from fault_injection.b3.bindings import router

        class Prepare:
            def prepare(self,router_logits):
                return self._prepare_with_dp_group(router_logits)
            def _prepare_with_dp_group(self,router_logits):
                group=self.moe_config.dp_group
                return group.all_gather(router_logits)
            def _finalize_with_dp_group(self,hidden_states):
                return get_dp_group().reduce_scatter(hidden_states)

        class Comm:
            def prepare(self,hidden_states,router_logits,replace_allreduce):
                return self.prepare_finalize.prepare(router_logits)

        tp,dp,world=[4,5],[0,2,4],list(range(6))
        rep=dict(engine=2,rank=4,tp=tp,dp=dp,ep=world,world=world,profile='q4')
        identity=dict(tp=tp,rank=4,ep=world,replica=rep,profile='q4')
        impl=Comm()
        impl.prepare_finalize=Prepare()
        cfg=impl.prepare_finalize.moe_config=NS(dp_group=NS(ranks=dp,rank_in_group=2),
             dp_size=3,pcp_size=1,num_experts=12,num_experts_per_tok=2,hidden_size=32,ep_size=6)
        impl.token_dispatcher=NS(top_k=2)
        expert=NS(router=object(),moe_config=cfg,quant_method=None)
        target=NS(experts=NS(is_internal_router=True,routed_experts=expert),gate=NS(weight=None))
        runner=NS(model=NS(named_modules=lambda **kw:[('block.mlp',target)]),
                  vllm_config=NS(model_config=NS(hf_text_config=cfg)))
        with ExitStack() as stack:
            for key,val in dict(runner_api='v2',shape=(12,0,32),sources=None,expert_methods=[object()],
                                branch_methods={'all_gather':(impl,impl.token_dispatcher)},inspect_path=impl,
                                owning_range=(8,10),location_identity='proof',
                                _selected_decoder=('block.mlp',NS(mlp=target))).items():
                stack.enter_context(patch.object(moe,key,return_value=val))
            stack.enter_context(patch.object(router,'linear_site',return_value=('block.mlp',target)))
            declared=NS(release=NS(profile='custom',family='dense'),
                        readers={r.consumer:r.key for r in (c.ROUTING,c.OVERFLOW)})
            stack.enter_context(patch.object(model,'service',return_value=declared))
            with patch.object(moe,'identify',return_value=adapters.LINEAR):
                for role in (c.ROUTING,c.OVERFLOW):
                    record,_,cls=moe.moe_candidate(runner,identity,role)
                    self.assertIs(cls,moe.GatheredDeclaredMoE)
                    self.assertTrue(issubclass(cls,moe.DeclaredMoE) and cls.joins_dummy)
                    self.assertEqual(record['dispatch']['ep_size'],6)
            with patch.object(moe,'identify',return_value=moe.Q4):
                view=moe.replica_inventory(runner,identity)
                self.assertEqual(view['expert_layout']['dp_size'],3)
                self.assertFalse(view['consumption_proven'])
                rep['dp']=[2,4]
                with self.assertRaisesRegex(ValueError,'MOE_REPLICA_SCOPE'):
                    moe.replica_inventory(runner,identity)

    def route(self,branch):
        ids=torch.tensor([[1],[0],[0],[0]],dtype=torch.int32)
        order=ids.flatten().argsort(stable=True)
        mapping=order.argsort().int()
        self.assertFalse(torch.equal(order,mapping.long()))
        # The old reader used destinations as origins and broke expert order.
        self.assertFalse(torch.equal(ids[mapping.long()],ids[order]))
        w=torch.ones(4,1)
        req=NS(topk_ids=ids,topk_weights=w,routing=NS(expert_map=torch.arange(4)))
        md=NS(topk_ids=ids,topk_weights=w,expert_map=req.routing.expert_map,
              reversed_local_input_permutation_mapping=mapping,hidden_shape_before_permute=(4,2))
        plan=combine.source_plan(branch,ids,req,md,[Span('r',0,4)],4,w.clone())
        if branch=='all_to_all_v':
            self.assertEqual(plan.local_order,tuple((i,0) for i in order.tolist()))
        return dict(plan=plan,md=md,expert_result=torch.ones(4,2),branch=branch),req

    def test_permutation_diagnostics(self):
        step,req=self.route('all_to_all_v')
        md=step['md']
        ids=req.topk_ids
        good=md.reversed_local_input_permutation_mapping
        def check(reason):
            with self.assertRaisesRegex(ValueError,'MOE_RETURN_MAPPING_UNPROVEN:'+reason):
                combine.source_plan('all_to_all_v',ids,req,md,[Span('r',0,4)],4,torch.ones(4,1))
        for bad,reason in ((good.argsort(),'SORT_ORDER'),(good[:3],'PERMUTATION'),
                           (torch.tensor([3,1,2,1]),'PERMUTATION'),(good+1,'PERMUTATION')):
            md.reversed_local_input_permutation_mapping=bad
            check(reason)
        md.reversed_local_input_permutation_mapping=good
        req.topk_ids=ids.roll(1,0)
        check('LOGICAL_PHYSICAL')
        req.topk_ids=ids
        md.topk_weights=req.topk_weights.clone()
        check('WEIGHTS')
        md.mc2_mask=torch.tensor([True,False,True,True])
        md.topk_weights=req.topk_weights
        with self.assertRaisesRegex(ValueError,'MC2_COMBINE_MAPPING_UNPROVEN:MASK'):
            combine.source_plan('mc2',ids,req,md,[Span('r',0,4)],4,torch.ones(4,1))

    def test_alltoall_inverse(self):
        step,req=self.route('all_to_all_v')
        spec=c.CONTRACTS[c.OVERFLOW_NAME]
        first=dict(permuted_tokens=step['expert_result'])
        self.assertIs(combine.private_combine('all_to_all_v',step,first,spec),first)
        args=dict(first,probs=req.topk_weights,sorted_indices=step["md"].reversed_local_input_permutation_mapping,restore_shape=(4,2))
        private=combine.private_combine('all_to_all_v',step,args,spec)
        self.assertEqual(private['probs'].flatten().tolist(),[1,1,0,0])
        self.assertEqual(step['metrics']['first_omitted'],(2,0))
        from fault_injection.b3.service_moe_call import DispatchProof
        proof=DispatchProof()
        proof.record(step,True)
        p=proof.snapshot()['non_self_inverse']
        self.assertEqual(p['changed'],1)
        w=p['witness']
        a,b,c2=w['slot'],w['destination'],w['next_destination']
        self.assertNotEqual(a,c2)
        self.assertEqual(args['sorted_indices'][[a,b]].tolist(),[b,c2])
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

class NativeFrontends(unittest.IsolatedAsyncioTestCase):
    async def _frontends(self, count, change):
        from dcatpfi_tools import service_dedicated_gate as gate
        from unittest.mock import AsyncMock
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg = config.Config(root/'model', '', '', root/'precision/control.sock', ())
            ready = [asyncio.Event() for _ in range(count)]
            end = asyncio.Event()
            async def app(scope, receive, send):
                if scope['type'] == 'lifespan':
                    await send(dict(type='lifespan.startup.complete'))
                    ready[scope['index']].set()
                    await end.wait()
                else:
                    await send(dict(type='http.response.start', status=200))
            servers = [gate.Middleware(app) for _ in ready]
            async def query(server, path='/v1/completions'):
                codes = []
                async def send(m):
                    if 'status' in m:
                        codes.append(m['status'])
                await server(dict(type='http', method='GET' if path=='/health' else 'POST',
                                  path=path), None, send)
                return codes
            instance = NS(close=AsyncMock(), failed=False, quarantined=False,
                          inflight=0, accepted=0, completed=0)
            starter = AsyncMock(return_value=instance)
            with patch.object(gate, 'lease', side_effect=AssertionError), \
                    patch.object(gate, 'settings', return_value=cfg), \
                    patch('dcatpfi_tools.service_socket.address', return_value=cfg.socket), \
                    patch('dcatpfi_tools.service_dedicated.start', starter):
                tasks = []
                try:
                    for i in reversed(range(count)):
                        core = NS(client_count=count, client_index=i)
                        server = NS(state=NS(engine_client=NS(engine_core=core)))
                        scope = dict(type='lifespan', app=server, index=i)
                        tasks.append(asyncio.create_task(servers[i](scope, None, AsyncMock())))
                        await asyncio.wait_for(ready[i].wait(), 2)
                        if i:
                            self.assertFalse(cfg.current.exists())
                        if i == 1:
                            early = asyncio.create_task(query(servers[i]))
                            await asyncio.sleep(0)
                    self.assertEqual(await early, [200])
                    starter.assert_awaited_once()
                    for s in servers:
                        self.assertEqual(await query(s), [200])
                        self.assertEqual(s.epoch_dir, cfg.directory())
                    original = cfg.directory()
                    if change == 'isolate':
                        (original/'isolated').touch()
                    elif change == 'abort':
                        gate.PairGate.abort(NS(root=original, index=0), 'abort')
                    elif change == 'remove':
                        cfg.current.unlink()
                    elif change == 'replace':
                        cfg.current.unlink()
                        config.begin(cfg)
                    for s in servers:
                        for path in ('/v1/completions', '/v1/chat/completions', '/health'):
                            self.assertEqual(await query(s, path), [503])
                        self.assertEqual(s.epoch_dir, original)
                    self.assertEqual(instance.completed, 1)
                finally:
                    end.set()
                    await asyncio.gather(*tasks)
                instance.close.assert_awaited_once()
                self.assertEqual(cfg.current.exists(), change == 'replace')

    async def test_one_controller_and_no_http_lease(self):
        await self._frontends(64, 'isolate')

    async def test_abort_denies_every_frontend(self):
        await self._frontends(4, 'abort')

    async def test_missing_boot_is_terminal(self):
        await self._frontends(2, 'remove')

    async def test_cannot_adopt_new_boot(self):
        await self._frontends(2, 'replace')

    async def test_leader_roster_and_invalid_counts(self):
        from dcatpfi_tools import service_dedicated_gate as gate, service_dedicated_single as single
        with patch.object(gate,'settings',return_value=object()), patch.object(single,'settings',return_value=object()):
            for n in (1,2,3,64,65,0,True,-2):
                valid=type(n) is int and 1<=n
                self.assertEqual(single.single_api_arg(NS(api_server_count=n)),valid)
                census=dict(api_count=n,apis=[0],api_roster={0:dict(pid=500,boot='a')})
                if valid:
                    self.assertEqual(gate.registered_apis(census,census),[0])
                    census['apis']=[1]
                with self.assertRaises(ValueError):
                    gate.registered_apis(census,census)

    async def test_timeout_before_write_preserves_open_epoch(self):
        from dcatpfi_tools import service_dedicated as d
        from dcatpfi_tools.service_control import reject
        from unittest.mock import Mock
        with TemporaryDirectory() as folder, patch.object(d,'settings',return_value=object()), \
                patch.object(d,'lease',side_effect=AssertionError):
            root=Path(folder)
            d.save(root/'open',dict(run='epoch',generation=2))
            async def transition(*args):
                d.save(root/'hold',dict(stage='prepare'))
                return reject('SERVICE_TRAFFIC_BUSY')
            gate=NS(root=root,quarantined=False,abort=Mock())
            c=NS(gate=gate,service='epoch',current=None,generation=3,_transition=transition)
            answer=await d.PairedControl.switch(c,NS(action='enable'),'item',{},0)
            self.assertEqual(answer,dict(exit_code=4,code='SERVICE_TRAFFIC_BUSY',state_unchanged=True))
            gate.abort.assert_not_called()
            self.assertEqual(c.generation,2)
            self.assertFalse((root/'hold').exists())
            self.assertEqual(d.read_record(root/'open'),dict(run='epoch',generation=2))

    async def test_late_dp_pause_is_resumed_once(self):
        from dcatpfi_tools.service_dedicated import drain_native
        calls=[]
        barrier=asyncio.Event()
        async def call(op,*args):
            calls.append((op,args))
            if op=='pause_generation':
                await barrier.wait()
            return [False if op=='is_scheduler_paused' else None]*2
        gate=NS(draining=None)
        self.assertFalse(await drain_native(gate,call,'pause_generation',timeout=.01))
        self.assertEqual(calls,[('pause_generation',('wait',False))])
        barrier.set()
        await gate.draining
        self.assertIsNone(gate.draining)
        self.assertEqual([x[0] for x in calls],['pause_generation','resume_scheduler','is_scheduler_paused'])
        self.assertTrue(await drain_native(gate,call,'pause_scheduler'))
        self.assertEqual(calls[-1],('pause_scheduler',('wait',False)))


class NativeObservers(unittest.TestCase):
    def test_before_after_native_and_restore(self):
        from fault_injection.b3.quant_squeeze_v2 import SqueezeV2
        class Module:
            n=0
            def forward(self,x):
                self.n+=1
                if x is None:
                    raise ValueError('NATIVE_FAILURE')
                return x
        for phase in ('before','after','native','restore'):
            obj=Module()
            hook=SqueezeV2.__new__(SqueezeV2)
            hook._init_schedule(obj,obj,None,None,False)
            def observer(base,x):
                if phase!='before':
                    base(x)
                raise ValueError('QSA_ORIGINAL_ROW_NOT_RESTORED' if phase=='restore' else 'BAD_OBSERVATION')
            with patch.object(config,'settings',return_value=object()):
                hook._bind(obj,'forward',observer)
            try:
                if phase=='native':
                    with self.assertRaisesRegex(ValueError,'NATIVE_FAILURE'):
                        obj.forward(None)
                elif phase=='restore':
                    with self.assertRaisesRegex(ValueError,'NOT_RESTORED'):
                        obj.forward(8)
                else:
                    self.assertEqual(obj.forward(8),8)
                    self.assertEqual(hook.stats.counts['failed'],1)
                    self.assertEqual(hook.first_failure['code'],'BAD_OBSERVATION')
                    self.assertEqual(hook.rejected,1)
                self.assertEqual(obj.n,1)
            finally:
                hook.detach()

    def test_prepare_returns_original_bad_frame_once(self):
        import threading
        from fault_injection.b3.quant_squeeze_v1 import SqueezeV1
        from fault_injection.b3.quant_squeeze_v2 import SqueezeV2
        for cls,args in ((SqueezeV2,()),(SqueezeV1,([0],))):
            hook=cls.__new__(cls)
            hook._init_schedule(None,None,None,None,False)
            hook.thread=threading.get_ident()
            hook.frame=object()
            actual=object()
            self.assertIs(hook.prepare(lambda *a:actual,None,*args),actual)
            self.assertIsNone(hook.frame)
            self.assertEqual(hook.rejected,1)
            self.assertEqual(hook.stats.counts['failed'],1)
            self.assertEqual(hook.first_failure['code'],'D032_DUPLICATE_FRAME')

    def test_independent_control_noise_and_real_drift(self):
        from fault_injection.b3 import service_replay_step as step
        replay=step.ReplayStep.__new__(step.ReplayStep)
        replay.live=NS(spec=NS(gain=1))
        row=torch.ones((1,2),dtype=torch.bfloat16)
        p=NS(normal=row, fault=row*.9921875, denominator=torch.ones(1),
             fault_denominator=torch.ones(1)*1.2)
        with patch.object(step,'replay_row',return_value=p):
            def run(native):
                replay.scope=dict(targets={0:(0,1)},query=[row],parts={},outputs={})
                replay.stage(0,'swa',[0,1],[5,6],[row,row],[row,row],native,1.)
            run(row*1.015625)
            self.assertEqual(replay.scope['parts'][0]['skip'],'BELOW_NATIVE_NOISE')
            self.assertFalse(replay.scope['outputs'])
            with self.assertRaisesRegex(ValueError,'MASS_REFERENCE_GAP'):
                run(row*2)

    def test_four_rounds_near_zero_and_nonfinite(self):
        from fault_injection.b3.bindings.guards import recomputed
        a=torch.tensor([1.,0.],dtype=torch.bfloat16)
        b=a.clone()
        b.view(torch.int16).add_(4)
        self.assertTrue(recomputed(a,b))
        self.assertFalse(recomputed(a,b*2))
        self.assertFalse(recomputed(a,b*float('nan')))

    def test_tied_readonly_heads_and_both_residual_orders(self):
        from fault_injection.b3.bindings.linear import decoder_checks
        class Model:
            def compute_logits(self,hidden_states):
                return self.logits_processor(self.lm_head,hidden_states)
            def get_submodule(self,path):
                return self
            def forward(self,hidden_states,positions):
                residual=self.mlp(hidden_states)
                hidden_states=residual+hidden_states
                return hidden_states+residual
        m=Model()
        m.model=NS(embed_tokens=NS(weight=torch.ones(3,4)))
        m.lm_head=NS(weight=m.model.embed_tokens.weight)
        m.logits_processor=NS()
        def test(role,adapter,path='lm_head'):
            decoder_checks(NS(model=m),[(path,m.lm_head)],dict(adapters=[adapter]),{}, {},role=role)
        test('head_reduction','independent_head')
        test('projection_output','nonfinite_head')
        test('mlp_output','standard_residual_add','layer.mlp')
        test('vocabulary','independent_head')
        m.lm_head=NS(weight=torch.ones(3,4))
        with self.assertRaisesRegex(ValueError,'HEAD_READER'):
            decoder_checks(NS(model=m),[('lm_head',m.model.embed_tokens)],
                           dict(adapters=['independent_head']),{}, {},role='vocabulary')
