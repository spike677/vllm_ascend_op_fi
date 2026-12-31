"""Exercise release selection before real installation and permission checks."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from dcatpfi_tools import service_dedicated_worker as worker, service_install, service_paired_commands as commands
from dcatpfi_tools.b3_public_names import service_public_names
from fault_injection.b3.service_expert_binding import ROUTE_NAMES
from fault_injection.b3 import service_model_manifest as model
from fault_injection.b3 import service_projection_binding as binding, service_layer_roles as layers
from fault_injection.b3.service_catalogue import NORM
from test_projection_manifest import selected_fixture
from test_projection_manifest_cli import resource


class Declared(TestCase):
    def setUp(self):
        self.dir=Path(self.enterContext(TemporaryDirectory())).resolve()
        self.file=self.dir/'model.json'
        self.enterContext(patch.dict(os.environ,DCAT_SERVICE_PROFILE='q4',
                                     DCAT_DEDICATED_DP='isolated-q4-2x2'))
        for k in (model.FILE,model.DIGEST,'DCAT_DEDICATED_TASK'):
            os.environ.pop(k,None)
        model._pin.cache_clear()
        self.addCleanup(model._pin.cache_clear)
        if Path(model.__file__).resolve().parents[2]==Path(__file__).resolve().parents[2]:
            self.enterContext(patch.object(model.plans,'checked_resource',side_effect=resource))
            self.enterContext(patch.object(service_install,'installed_files',
                              return_value=dict(sha256='f'*64,version='1')))
            self.enterContext(patch.object(commands,'installed_files',service_install.installed_files))
            model.plans.bundled.cache_clear()
            self.addCleanup(model.plans.bundled.cache_clear)
        self.doc=model.builtin('q4')

    def select(self,doc):
        raw=model.encode(doc)
        self.file.write_bytes(raw)
        os.environ.update(DCAT_MODEL_FILE=str(self.file),DCAT_MODEL_SHA256=sha256(raw).hexdigest())
        return model.service(check_request=True)

    def test_pinned_unchanged_until_new_instance(self):
        default=model.plans.installed()
        self.assertEqual(len(worker.scope()),3)
        selected=self.select(self.doc)
        self.assertEqual(default[1]['models']['q4'],model.plans.installed()[1]['models']['q4'])
        self.assertEqual(model.plans.installed()[0],selected.receipt['digest'])
        from tools.service_validation import visual_cases as cases
        self.assertEqual(set(worker.scope()),{*ROUTE_NAMES,*cases.EXTENDED_NAMES,*cases.TEXT_DELTA_NAMES,
            'b3.row18.norm_output','b3.row14.key_integer_quant.token_post','b3.row15.alias_write_loss',
            'b3.row40.kv_misdirect.in_block','b3.row41.kv_tail_corruption',
            'b3.row3.activation_precision','b3.row7.mlp_contribution_loss','b3.row24.sampling_noise_bias',
            'b3.row12.vocabulary_collapse','b3.row19.accumulation_precision',
            'b3.row23.nonfinite_projection','b3.row39.accumulation_range',*cases.ATTENTION_DELTA_NAMES,*worker.PATCH_NAMES,worker.TP_NAME})
        self.assertFalse(worker.selected_local('b3.row40.kv_misdirect.previous_seed'))
        self.assertEqual(worker.selected_local('b3.row41.kv_tail_corruption'),'q4-dp-cache')
        self.assertEqual(sum(map(worker.selected_text,worker.scope())),5)
        self.file.write_bytes(b'bad')
        self.assertIs(model.service(),selected)
        ids=[dict(model_release=deepcopy(selected.receipt)) for _ in range(4)]
        self.assertEqual(model.check_members(ids),selected.receipt)
        ids[-1]['model_release']['revision']=2
        with self.assertRaisesRegex(ValueError,'WORKER_RELEASE'):
            model.check_members(ids)
        os.environ.pop(model.FILE)
        with self.assertRaisesRegex(ValueError,'REBIND_REQUIRED'):
            model.service(check_request=True)
        self.assertIs(model.service(),selected)
        model._pin.cache_clear()
        with self.assertRaisesRegex(ValueError,'FILE'):
            worker.scope()
        os.environ[model.FILE]=str(self.file)
        with self.assertRaisesRegex(ValueError,'DIGEST'):
            worker.scope()

    def test_update_decoder_location_without_replacing_wheel(self):
        initial=self.select(self.doc)
        runner,x=selected_fixture(initial.release,self.dir)
        cfg=runner.vllm_config.model_config
        cfg.hf_config.model_type='qwen4_exp'
        text=cfg.hf_text_config
        text.model_type='qwen4_exp_text'
        text.layer_types=['indexed_attention' if k=='full_attention' else k for k in text.layer_types]
        x.update(model_release=initial.receipt)
        self.enterContext(patch.object(binding,'artifacts'))
        cache=binding.bind(runner,x,x['boot'])
        self.assertEqual(len(cache.pins),60)
        standalone=binding.bind_selected(runner,x,x['boot'],initial.release)
        with self.assertRaisesRegex(ValueError,'SELECTION_DRIFT'):
            standalone.check_generation(runner,x,x['boot'])
        # Simulate a fresh instance, never a rebind while live.
        model._pin.cache_clear()
        moved=deepcopy(self.doc)
        moved.update(revision=2)
        moved['layer_roles']['root']='model.layers'
        current=self.select(moved)
        self.assertNotEqual(initial.receipt['effective'],current.receipt['effective'])
        with self.assertRaisesRegex(ValueError,'SELECTION_DRIFT'):
            cache.check_generation(runner,x,x['boot'])
        with self.assertRaisesRegex(ValueError,'SERVICE_RELEASE'):
            binding.bind(runner,x,x['boot'])
        x.update(boot='new',model_release=current.receipt)
        with self.assertRaisesRegex(ValueError,'SELECTION_LAYER_ROOT'):
            binding.bind(runner,x,x['boot'])
        runner.model.model=runner.model.language_model.model
        with self.assertRaisesRegex(ValueError,'ROOT_OR_LAYER_COUNT'):
            binding.bind(runner,x,x['boot'])
        del runner.model.language_model
        other=binding.bind(runner,x,x['boot'])
        other.check_generation(runner,x,x['boot'])
        self.assertNotEqual(cache.logical,other.logical)
        self.assertEqual({k:v.split('.layers.')[1] for k,v in cache.logical.items()},
                         {k:v.split('.layers.')[1] for k,v in other.logical.items()})
        _,axis=layers.text_axis(runner,'q4')
        paths=layers.paths('q4',NORM,axis)
        self.assertTrue(paths and all(p.startswith('model.layers.') for p in paths))
        model._pin.cache_clear()
        moved['layer_roles']['root']='arbitrary.module.layers'
        with self.assertRaisesRegex(ValueError,'ROOT'):
            self.select(moved)

    def test_export_mixed_roles_and_reject_mismatch(self):
        from tools.service_validation.paired_accept import selected
        active=self.select(self.doc)
        folder=self.dir/'export'
        names=service_public_names(model='q4')
        commands.export(folder,names)
        impl=service_install.installed_files()
        def read():
            return selected(folder,impl['sha256'],impl['version'])
        rows,summary=read()
        self.assertEqual(summary['model_release'],active.receipt)
        self.assertEqual(set(worker.scope()),{r['internal'] for r in rows})
        self.assertEqual([r['task'] for r in rows].count('q4-dp-text'),5)
        self.assertEqual([r['task'] for r in rows].count('q4-dp-cache'),4)
        self.assertEqual([r['task'] for r in rows].count('q4-ep-routes'),2)
        self.assertEqual([r['task'] for r in rows].count('q4-dp-roles'),3)
        self.assertEqual([r['task'] for r in rows].count('q4-dp-head'),4)
        self.assertEqual([r['task'] for r in rows].count('q4-dp-attention'),2)
        self.assertEqual([r['task'] for r in rows].count('visual'),5)
        self.assertEqual([r['task'] for r in rows].count('q4-dp-sum'),1)
        self.assertEqual(summary['actions'],102)
        self.assertEqual({r['public'] for r in rows},
                         {'moe.expert_overflow','moe.router_round','quant.saturation','quant.activation_requant','quant.batch_scale_crowding',
                          'quant.scale_overestimate','projection.input_buffer_swap','quant.rounding_bias',
                          'quant.scale_transfer_corruption','quant.previous_token_scale','norm.output_gain','norm.variance_under',
                          'norm.variance_over','rope.position_row_swap','rope.position_clip',
                          'attention.alias_write_loss','kv.key_quant.int4.token_post','kv.misdirect.in_block','kv.tail_corruption',
                          'mlp.contribution_loss','activation.swiglu_precision','sampling.repeat_counter',
                          'lm_head.vocabulary_collapse','lm_head.accumulation_precision',
                          'projection.nonfinite','matmul.accumulation_range',
                          'attention.destination_misdirect','attention.denominator_proxy',
                          'vision.compute_precision','vision.spatial_padding','vision.image_previous','vision.operand_quant','vision.input_quant','comm.allreduce_quant.entry'})
        self.assertFalse(summary['qualification_granted'])
        path=folder/'commands.json'
        doc=json.loads(path.read_bytes())
        doc['model_release']['revision']+=1
        path.write_bytes(json.dumps(doc).encode())
        with self.assertRaisesRegex(ValueError,'FIELD_CFE_IDENTITY'):
            read()

    def test_declared_read_only_four_member_startup(self):
        import asyncio
        from test_paired_q4 import Deployment
        from test_text_replica import Replica,adapter
        from test_text_plan_reuse import NORMALIZE
        from test_paired_combined import fixture, facts
        from tools.service_validation import paired_accept as entry
        from fault_injection.b3.service_admission import location_identity
        field=Deployment()
        asyncio.run(field.asyncSetUp())
        case=Replica()
        self.addCleanup(case.doCleanups)
        case.setUp()
        from test_cache_replica import install, many, cache
        import sys
        pool=Replica()
        self.addCleanup(pool.doCleanups)
        pool.setUp()
        local=Replica()
        self.addCleanup(local.doCleanups)
        local.setUp()
        teams=Replica()
        self.addCleanup(teams.doCleanups)
        teams.setUp()
        attention=Replica()
        self.addCleanup(attention.doCleanups)
        attention.setUp()
        from test_head_replica import Heads,h as head
        head_test=Heads()
        self.addCleanup(head_test.doCleanups)
        from test_replica_switch import Pair,Q,targets
        pair=Pair(Q)
        _,patch_sites=targets(pair.census,pair.modules)
        head_group=head_test.setup_group()
        os.environ.pop('DCAT_DEDICATED_TASK')
        # Install the same reviewed miniature axis on independent mock readers.
        install(self,pool)
        os.environ.pop('DCAT_DEDICATED_TASK')
        case.review_axis(['linear_attention']*3+['indexed_attention'])
        release=self.select(self.doc).receipt
        original=case.ids
        for identity in original:
            identity['model_release']=release
        # Bind the text sites *after* pinning the selected manifest. Source
        # geometry happens to agree, but an installed resource has its own digest.
        case.inv=[adapter.Inventory(r,x) for r,x in zip(case.runners,original,strict=True)]
        text_sites={n:case.review(n) for n in adapter.NAMES}
        view=field.apis[0]
        view['model_release']=release
        rows=commands.records(set(service_public_names(model='q4')))
        plan=dict(task='model.1',model_release=release)
        # Independently model all declared operations on one synthetic boot. The
        # miniature projection/text fixtures supply the per-operator facts.
        for i,(member,text,identity) in enumerate(zip(view['identity'],case.ids,view['sites'],strict=True)):
            member.update(runtime=text['runtime'],model_release=release)
            identity['sites']={}
            for n,records in text_sites.items():
                site=records[i]
                site['witness']=adapter._witness(member,site)
                identity['sites'][n]=site
        self.assertEqual(fixture.scope.installed()[0],release['digest'])
        kinds=['linear_attention']*3+['indexed_attention']
        pool.review_axis(kinds)
        for x in pool.ids:
            x['model_release']=release
        many(self,pool,kinds=kinds)
        for member,inv,item in zip(view['identity'],pool.inv,view['sites'],strict=True):
            with patch.dict(sys.modules,inv.runner.loaded):
                cache_sites=inv.discovery(cache.DECLARED)
            for site in cache_sites.values():
                self.assertTrue(site.get('candidate_only'),site)
                site['witness']=cache._proof(member,site)
            item['sites'].update(cache_sites)
        from test_local_roles import install as install_local, roles
        local.review_axis(kinds)
        for identity in local.ids:
            identity['model_release']=release
        install_local(self,local,kinds)
        os.environ.pop('DCAT_DEDICATED_TASK')
        for member,inv,item in zip(view['identity'],local.inv,view['sites'],strict=True):
            with patch.dict(sys.modules,inv.runner.loaded):
                selected=inv.discovery(roles.NAMES)
            for site in selected.values():
                self.assertTrue(site.get('candidate_only'),site)
                site['witness']=roles._proof(member,site)
            item['sites'].update(selected)
        for member,inv,item in zip(view['identity'],head_group.inv,view['sites'],strict=True):
            with patch.dict(sys.modules,inv.runner.loaded):
                found=inv.discovery(head.NAMES)
            for site in found.values():
                self.assertTrue(site.get('candidate_only'),site)
                site['witness']=head._proof(member,site)
            item['sites'].update(found)
        from test_attention_execution import Entry as AttentionEntry,a as attn
        attention.review_axis(kinds)
        for identity in attention.ids:
            identity['model_release']=release
        attn_case=AttentionEntry('test_entries')
        self.addCleanup(attn_case.doCleanups)
        attn_case.configure(attention)
        os.environ.pop('DCAT_DEDICATED_TASK')
        for member,inv,item in zip(view['identity'],attention.inv,view['sites'],strict=True):
            with patch.dict(sys.modules,inv.runner.loaded):
                found=inv.discovery(attn.NAMES)
            for site in found.values():
                self.assertTrue(site.get('candidate_only'),site)
                site['witness']=attn._proof(member,site)
            item['sites'].update(found)
        from test_tp_execution import Entry as TpEntry,tp
        teams.review_axis(kinds)
        for identity in teams.ids:
            identity['model_release']=release
        tp_case=TpEntry('test_entries')
        self.addCleanup(tp_case.doCleanups)
        tp_case.configure(teams)
        os.environ.pop('DCAT_DEDICATED_TASK')
        for x,inv,item in zip(view['identity'],teams.inv,view['sites'],strict=True):
            with patch.dict(sys.modules,inv.runner.loaded):
                rec=inv.discovery(tp.NAMES)[tp.TP_NAME]
            self.assertTrue(rec.get('candidate_only'),rec)
            rec['witness']=location_identity(x,rec['site'],rec['method'],rec['ownership'],
                            dict(operands=rec['operands'],role=tp.CONTRACTS[tp.TP_NAME].role.version,
                                 dispatch=rec['dispatch']))
            item['sites'][tp.TP_NAME]=rec
        from fault_injection.b3.service_visual_site import INTERFACE
        from fault_injection.b3.service_catalogue import PATCH
        for x,item in zip(view['identity'],view['sites'],strict=True):
            ordinal=x['tp'].index(x['rank'])
            rec=deepcopy(next(iter(patch_sites.values())))
            rec['dispatch'].pop('sources')
            rec['dispatch'].update(group=x['tp'],interface=INTERFACE['q4'])
            rec['ownership'].update(rank=x['rank'],ordinal=ordinal)
            rec['witness']=location_identity(x,rec['site'],rec['method'],rec['ownership'],
                              dict(operands=rec['operands'],role=PATCH.version,dispatch=rec['dispatch']))
            for n in worker.PATCH_NAMES:
                item['sites'][n]=deepcopy(dict(rec,candidate_only=True,reason='DP2_READ_ONLY'))
        from test_paired_route_receipts import attach
        from dcatpfi_tools.service_replicas import merge_views
        with patch('test_paired_route_receipts.MANIFEST',release['digest']):
            attach(view,merge_views([view]),depth=len(kinds))
        for row in rows:
            name=row['internal']
            if name in (*text_sites,*cache.DECLARED,*roles.NAMES,*head.NAMES,*attn.NAMES,
                        *worker.PATCH_NAMES,*tp.NAMES,*ROUTE_NAMES):
                continue
            samples=facts(name).case.view['sites']
            for x,item,source in zip(view['identity'],view['sites'],samples,strict=True):
                rec=source['sites'][name]
                for role in (('qsa',) if row['operation']['mode']=='previous_scale' else ('qsa','expert')):
                    loc=rec[role]
                    loc['witness']=location_identity(x,loc['site'],loc['method'],loc['ownership'],
                        dict(ticket=loc['ticket'],dispatch=loc['dispatch']))
                rec['witness']=rec['binding']=fixture.scope._proof(rec,x)
                item['sites'][name]=rec
        def review(snapshot):
            return entry.startup(snapshot,rows,plan,run=field.run_id,installed='b'*64,
                                 expected=field.expected)
        result=review(view)
        self.assertEqual(len(result['entries']),34)
        from fault_injection.b3.service_persistent_spec import PERSISTENT_NAMES
        absent=result['persistent_startup']
        self.assertFalse(absent['recorded'])
        self.assertEqual(set(absent['by_name']),set(PERSISTENT_NAMES))
        self.assertTrue(all(s['reason']=='STARTUP_NOT_RECORDED' and not s['executable']
                            for s in absent['by_name'].values()))
        observed=deepcopy(view)
        observed['persistent_startup']=dict(schema='persistent-startup.1',run=field.run_id,
            api_boot=view['api_boot'],implementation='b'*64,manifest=plan['model_release']['digest'],
            executable=False,restart_authorized=False,workers=[
                {n:dict(rank=i['rank'],boot=i['boot'],reason='fixture unavailable') for n in PERSISTENT_NAMES}
                for i in view['identity']])
        audit=review(observed)
        self.assertTrue(audit['persistent_startup']['recorded'])
        self.assertEqual(audit['ready'],result['ready'])
        for report in audit['persistent_startup']['by_name'].values():
            self.assertEqual(report['recovery'],'RESTART_REQUIRED')
            self.assertFalse(report['executable'] or report['restart_authorized'] or report.get('binding'))
        for fault in ('manifest','restart_authorized','lost','stale'):
            broken=deepcopy(observed)
            section=broken['persistent_startup']
            if fault=='lost':
                section['workers'].pop()
            elif fault=='stale':
                section['workers'][-1][PERSISTENT_NAMES[0]]['boot']='other'
            else:
                section[fault]=True
            with self.assertRaisesRegex(ValueError,'PERSISTENT_STARTUP_'):
                review(broken)
        edge=result['entries']['quant.previous_token_scale']
        self.assertEqual(edge['roles'],['qsa'])
        self.assertEqual(edge['targets']['w13'],[])
        self.assertEqual(edge['targets']['scale_edge']['control'],'index')
        self.assertEqual(result['entries']['comm.allreduce_quant.entry']['protocol'],'q4-dp-sum')
        self.assertNotIn('comm.allreduce_quant.native',result['entries'])
        for row in rows:
            if row['task']=='visual':
                proof=result['entries'][row['public']]
                self.assertEqual(proof['protocol'],'visual')
                self.assertEqual(proof['targets'],['visual.patch_embed.proj'])
        for public in ('attention.destination_misdirect','attention.denominator_proxy'):
            proof=result['entries'][public]
            self.assertEqual(proof['protocol'],'q4-dp-attention')
            self.assertEqual(len(proof['targets']),1)
        for k in ('lm_head.vocabulary_collapse','lm_head.accumulation_precision','projection.nonfinite',
                  'matmul.accumulation_range'):
            self.assertEqual(result['entries'][k]['protocol'],'q4-dp-head')
            self.assertEqual(result['entries'][k]['targets'],[head.vocabulary.SITE])
            shards=result['entries'][k]['vocabulary_groups']
            self.assertEqual([g['members'] for g in shards],list(map(list,result['tp'])))
            for g in shards:
                self.assertEqual([s['rank'] for s in g['shards']],g['members'])
                if k=='lm_head.vocabulary_collapse':
                    self.assertEqual(sum(s['owner'] for s in g['shards']),1)
                    self.assertEqual(sum(s['undo_bytes']>0 for s in g['shards']),1)
        for public in ('mlp.contribution_loss','activation.swiglu_precision','sampling.repeat_counter'):
            proof=result['entries'][public]
            self.assertEqual(proof['protocol'],'q4-dp-roles')
            self.assertEqual(len(proof['targets']),1 if public=='sampling.repeat_counter' else len(kinds))
        self.assertEqual(len(result['entries']['moe.expert_overflow']['targets']),len(kinds))
        self.assertEqual(result['entries']['attention.alias_write_loss']['protocol'],'q4-dp-cache')
        from tools.service_validation import paired_routes,paired_q4
        census=merge_views([view])
        grant=dict(scope='isolated-development',expires=999,boots=dict(zip(map(str,result['members']),
                   result['boots'],strict=True)),targets={r['internal']:result['entries'][r['public']]['witnesses']
                                                         for r in rows})
        grant['sha256']=sha256(json.dumps(grant,sort_keys=True).encode()).hexdigest()
        for row in rows:
            n=row['internal']
            if n in worker.PATCH_NAMES:
                from tools.service_validation import paired_images
                from fault_injection.b3.service_snapshot_ownership import Owners
                owners=Owners.bind(census,view['identity'])
                receipt=paired_images.bind(view,census,owners,row,grant)
                self.assertTrue(receipt.visual)
                for program,family in (('dcat','dcat'),('dcatpfi-registry','registry')):
                    self.assertEqual(receipt.commands(program)[1]['open'],row[family]['enable'])
                continue
            if n not in ROUTE_NAMES:
                continue
            paired_q4.check_route_permit([view],census,n,grant)
            for program,action in (('dcat',row['dcat']),('dcatpfi-registry',row['registry'])):
                _,argv=paired_routes.commands(n,row['public'],program,api=view)
                self.assertEqual(argv['open'],action['enable'])
                self.assertEqual(len(argv['open']),3)
                with self.assertRaisesRegex(ValueError,'ROUTE_DECLARED_AXIS'):
                    paired_routes.commands(n,row['public'],program,api=dict(view,model_release={}))
            broken=deepcopy(grant)
            broken['targets'][n].pop(str(result['members'][-1]))
            with self.assertRaisesRegex(ValueError,'PAIRED_PERMIT_TARGETS'):
                paired_q4.check_route_permit([view],census,n,broken)
        cold=deepcopy(view)
        cold['sites'][0]['sites'][cache.ALIAS_NAME]=dict(candidate_only=False,reason='ALIAS_LAUNCHER_NOT_LOADED')
        pending=review(cold)['entries']['attention.alias_write_loss']
        self.assertTrue(pending['requires_unarmed_decode'])
        self.assertFalse(pending['witnesses'])
        self.assertFalse(pending['targets'])
        self.assertEqual(pending['status'],'warmup_pending')
        self.assertEqual(len(result['ready']),34)
        fused=deepcopy(view)
        for member in fused['sites']:
            member['sites']['b3.row31.previous_token_scale']=dict(candidate_only=False,
                reason='PREDECESSOR_NO_SEPARATE_SHARED_READER')
            if member is fused['sites'][0]:
                with self.assertRaisesRegex(ValueError,'STARTUP_SCALE_MIXED'):
                    review(fused)
        unavailable=review(fused)
        self.assertEqual(set(result['ready'])-set(unavailable['ready']),{'quant.previous_token_scale'})
        self.assertFalse(unavailable['entries']['quant.previous_token_scale']['witnesses'])
        head_name='lm_head.vocabulary_collapse'
        refusal=dict(candidate_only=False,reason='VOCAB_NORMAL_GATHER_REQUIRED')
        cold['sites'][2]['sites'][head.VOCAB_NAME]=refusal
        subset=review(cold)
        self.assertEqual(len(subset['ready']),32)
        self.assertEqual(set(result['ready'])-set(subset['ready']),{head_name,'attention.alias_write_loss'})
        self.assertEqual(subset['entries'][head_name]['status'],'not_applicable')
        self.assertFalse(subset['entries'][head_name]['witnesses'])
        self.assertEqual(subset['entries'][head_name]['missing'][0]['ranks'],[result['members'][2]])
        cold['sites'][0]['sites'][head.VOCAB_NAME]=dict(refusal,reason='BROKEN_OWNER')
        with self.assertRaisesRegex(ValueError,'STARTUP_HEAD_MIXED'):
            review(cold)
        self.assertEqual(len(result['members']),4)
        self.assertFalse(result['write_permitted'] or result['consumption_proven'])
        self.assertEqual(result['entries']['norm.output_gain']['protocol'],'q4-dp-text')
        for mutate in (lambda v:v['sites'].pop(),lambda v:v['identity'][1].update(boot='other'),
                       lambda v:v['sites'][1]['sites'][tp.TP_NAME]['dispatch'].update(op='MAX'),
                       lambda v:v['sites'][2]['sites'][tp.TP_NAME]['dispatch'].update(group=v['identity'][2]['ep']),
                       lambda v:v['sites'][3]['sites'][tp.TP_NAME]['dispatch'].update(op='REDUCE_SCATTER'),
                       lambda v:v['sites'][3]['sites'][roles.GATE_NAME]['dispatch']['paths'].pop(),
                       lambda v:v['sites'][3]['sites'][worker.PATCH_NAMES[0]]['dispatch'].update(operation='linear'),
                       lambda v:v['sites'][1]['sites'][worker.PATCH_NAMES[1]].update(permit='unexpected'),
                       lambda v:v['sites'][2]['sites'][worker.PATCH_NAMES[-1]].update(witness='0'*64),
                       lambda v:v['sites'][3]['sites'][attn.MASS_NAME]['dispatch'].update(group=[0,1]),
                       lambda v:v['sites'][1]['sites'][attn.DESTINATION_NAME].update(boot='wrong'),
                       lambda v:v['sites'][0]['sites'][head.VOCAB_NAME]['dispatch'].update(group=[1,3]),
                       lambda v:v['sites'][2]['sites'][head.ORDER_NAME]['dispatch'].update(gather='none'),
                       lambda v:v['sites'][3]['sites'][head.RANGE_NAME].update(boot='other'),
                       lambda v:v['sites'][1]['sites'][roles.SAMPLING_NAME]['semantic'].update(mode='exponential_noise'),
                       lambda v:v['sites'][0]['sites'][roles.MLP_NAME]['dispatch'].update(consumer='bad'),
                       lambda v:v['identity'][2].pop('model_release'),
                       lambda v:v['sites'][1]['sites'].pop(NORMALIZE),
                       lambda v:v['sites'][2]['sites'][cache.ADDRESS_NAME]['dispatch']['paths'].pop(),
                       lambda v:v['sites'][3]['sites'][cache.ALIAS_NAME].update(reason='BAD_READER'),
                       lambda v:v['sites'][2]['sites'][NORMALIZE].update(permit='stale'),
                       lambda v:v['sites'][2]['sites'].pop('b3.row6.position_clip'),
                       lambda v:v['sites'][0]['sites']['b3.row30.norm_variance_under']['dispatch'].update(
                           name='b3.row30.norm_variance_over'),
                       lambda v:v['sites'][0]['sites'][NORMALIZE]['dispatch'].update(manifest='0'*64),
                       lambda v:v['sites'][3]['sites']['b3.row9.quant_saturation'].pop('expert')):
            snapshot=deepcopy(view)
            mutate(snapshot)
            with self.assertRaises((KeyError,ValueError)):
                review(snapshot)

    def test_declared_projection_cycles(self):
        from test_combined_modes import replay
        from dcatpfi_tools import service_combined as bridge
        from test_combined_session import scope
        from types import SimpleNamespace
        selected=self.select(self.doc)
        control,bundles,sessions,denials=replay(self.dir)
        self.assertTrue(all(item['refused'] and item['binding'] is None for item in denials))
        self.assertEqual([n for _,n in sessions],[*bridge.names(),bridge.saturation()])
        self.assertEqual(scope.installed()[0],selected.release.digest)
        for identity in control.identity:
            self.assertEqual(identity['model_release'],selected.receipt)
        for (index,name),rows in sessions.items():
            sites=[bundle[name] for bundle in bundles]
            held,status,stopped=map(list,zip(*rows,strict=True))
            active={str(s['rank']):s for s in sites}
            bridge.verify_prepared(held,active,control.owners,name)
            plan=bridge.service_plan(name,control.owners,sites,profile='q4')
            ctl=SimpleNamespace(**vars(control),active_discovery=active,current=dict(key=status[0]['key']),
                                held=held,_active_plan=plan)
            proof=bridge.reconcile(ctl,deepcopy(status))
            self.assertEqual(proof,bridge.finish(ctl,deepcopy(stopped)))
            edge=bridge.CONTRACTS[name].mode=='previous_scale'
            self.assertEqual(proof['effective_tokens'],6 if edge else 3)
            from tools.service_validation import paired_combined
            active=json.loads(json.dumps(status))
            bridge.reconcile(ctl,active)
            seen=paired_combined.wave(ctl,active,proof,None,2)
            self.assertEqual(seen['requests_by_engine'],[2,0])
            if bridge.CONTRACTS[name].mode=='shared_int8':
                self.assertGreater(seen['shared']['expert']['joint_slots'],0)
                self.assertGreater(seen['shared']['qsa']['joint_slots'],0)
                self.assertFalse(any(seen['shared']['qsa']['joint_by_owner'][2:]))
                self.assertTrue(any(seen['shared']['expert']['joint_by_owner'][2:]))
            if bridge.CONTRACTS[name].mode=='transfer':
                self.assertEqual(len(seen['changed_by_path']),len(rows))
            self.assertEqual([v['qsa_changed_reads'] for v in proof['members']],[20,20,0,0])
            if edge:
                self.assertEqual(plan.roles,('qsa',))
                self.assertEqual([v['outcomes']['cross_changed'] for v in seen['qsa']],[10,10,0,0])
                self.assertFalse(any('expert' in v['branches'] for v in active))
                self.assertTrue(all(v['branches']['qsa']['scale_history_released'] for v in stopped))
                continue
            self.assertTrue(all(v['expert_changed_calls']>0 for v in proof['members']))
            self.assertTrue(all(v['remote_to_idle']==v['expert_pairs']>0 for v in proof['members'][2:]))
            mode=bridge.CONTRACTS[name].mode
            self.assertEqual(bool(proof['missing']),mode not in ('previous','transfer'))
            broken=deepcopy(status)
            linear=broken[0]['branches']['qsa']
            if mode=='transfer':
                linear['events']['scaled_rows']-=1
                with self.assertRaisesRegex(ValueError,'COMBINED_TRANSFER_ROWS'):
                    bridge.reconcile(ctl,broken)
            elif mode=='shared_int8':
                linear['multi_changed_rows'].clear()
                with self.assertRaisesRegex(ValueError,'COMBINED_SHARED_DOMAIN'):
                    bridge.reconcile(ctl,broken)

    def test_previous_scale_audit(self):
        import test_combined_session as fixture
        from test_paired_combined import facts, audit
        selected=self.select(self.doc)
        self.assertEqual(fixture.scope.installed()[0],selected.release.digest)
        ev=facts('b3.row31.previous_token_scale')
        from dcatpfi_tools.b3_cli import render
        from types import SimpleNamespace
        for verb, payload in [('query',dict(combined=ev.summary)),
                              ('clean',dict(evidence=dict(combined=ev.summary)))]:
            cmd=SimpleNamespace(verb=verb,name='quant.previous_token_scale')
            text='\n'.join(render(cmd,dict(ledger_view=[],**payload)))
            self.assertEqual(text.count('QSA 读取'),4)
            self.assertNotIn('专家读取',text)
        invalid=deepcopy(ev.summary)
        del invalid['members'][0]['qsa_reads']
        with self.assertRaises(KeyError):
            render(cmd,dict(ledger_view=[],combined=invalid))
        def observe(rows):
            return audit.wave(ev.controller,rows,ev.summary,None,4)
        out=observe(ev.rows)
        self.assertEqual((out['requests_by_engine'],out['tokens']),([2,2],12))
        self.assertTrue(out['schedule_complete'])
        self.assertFalse(any(out['missing_qsa_by_rank']))
        self.assertEqual(len(audit.restored(ev.controller,ev.rows,ev.clean)),4)
        for change in (lambda r:r.pop(), lambda r:r.reverse(),
                       lambda r:r[1].update(boot='f'*32),
                       lambda r:r[2]['branches'].update(expert={}),
                       lambda r:r[3]['branches']['qsa']['changed_rows'].clear()):
            corrupt=deepcopy(ev.rows)
            change(corrupt)
            with self.assertRaises(ValueError):
                observe(corrupt)
        bad=deepcopy(ev.clean)
        bad['applied'][2]['branches']['qsa']['scale_history_released']=False
        with self.assertRaisesRegex(ValueError,'PREDECESSOR_RELEASE'):
            audit.restored(ev.controller,ev.rows,bad)

    def test_blue_order_unmodified_arguments(self):
        from test_combined_trial import read_trial
        from tools.service_validation import visual_cases as cases
        os.environ['DCAT_DEDICATED_DP']='isolated-q4-2x1'
        self.select(self.doc)
        from fault_injection.b3.service_head_replica import NAMES
        self.assertFalse(set(worker.scope())&set(NAMES))
        self.assertFalse(any(map(worker.selected_local,NAMES)))
        self.assertIsNone(worker.selected_local(worker.TP_NAME))
        self.assertNotIn(worker.TP_NAME,worker.scope())
        exists=Path.exists
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            state=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                 protocol='q4-combined',exercise=cases.BOUND_CYCLES))
        self.assertEqual(state['EXERCISES'],[cases.BOUND_NAMES[0],state['NORM'],*cases.BOUND_NAMES[1:]])
        from fault_injection.b3.service_cache_replica import DECLARED
        self.assertEqual(set(state['EXERCISES']),set(worker.scope())-set(DECLARED)-set(ROUTE_NAMES)-
                         {cases.PREDECESSOR_NAME}-set(cases.QUANT_NAMES)-set(cases.TEXT_DELTA_NAMES)-set(cases.ROLES_DELTA_NAMES)-set(cases.ATTENTION_DELTA_NAMES)-set(worker.PATCH_NAMES))
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            extra=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                  protocol='q4-combined',exercise=cases.QUANT_DELTA))
        self.assertEqual(tuple(extra['EXERCISES']),cases.QUANT_NAMES)
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            edge=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                  protocol='q4-combined',exercise=cases.EDGE_DELTA))
        self.assertEqual(edge['EXERCISES'],[cases.PREDECESSOR_NAME])
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            text=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                 protocol='q4-combined',exercise=cases.TEXT_DELTA))
        self.assertEqual(tuple(text['EXERCISES']),cases.TEXT_DELTA_NAMES)
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            cache=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                  protocol='q4-combined',exercise=cases.CACHE_DELTA))
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            tail=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                  protocol='q4-combined',exercise=cases.TAIL_DELTA))
        self.assertEqual(tuple(tail['EXERCISES']),cases.TAIL_DELTA_NAMES)
        self.assertEqual(tail['TEXT_LENGTH'],8)
        self.assertEqual(tuple(cache['EXERCISES']+tail['EXERCISES']),DECLARED)
        self.assertFalse(set(cache['EXERCISES'])&set(tail['EXERCISES']))
        self.assertEqual(cache['TEXT_LENGTH'],8)
        self.assertTrue(all(worker.selected_local(n)=='q4-dp-cache' for n in DECLARED))
        self.assertFalse(set(DECLARED)&(set(state['EXERCISES'])|set(text['EXERCISES'])|set(extra['EXERCISES'])))
        from tools.service_validation import build_dedicated
        for flags in (dict(visual_delta=True),dict(attention_delta=True),dict(roles_delta=True),dict(tail_delta=True),dict(text_delta=True),dict(quant_delta=True),dict(bound_cycles=False)):
            with self.assertRaises(ValueError):
                opts=dict(model_file='q4.model.json',bound_cycles=True,combined=True,cache_delta=True)
                build_dedicated.stage(None,None,**dict(opts,**flags))
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            opts=dict(model='q4',operation='dedicated-visual',api_count=1,
                      protocol='q4-combined',exercise=cases.ROUTE_DELTA)
            with self.assertRaisesRegex(ValueError,'ROUTE_DELTA_WAVES'):
                read_trial(opts)
            route=read_trial(dict(opts,route_waves=cases.ROUTE_WAVES))
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            roles=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                  protocol='q4-combined',exercise=cases.ROLES_DELTA))
        self.assertEqual(tuple(roles['EXERCISES']),cases.ROLES_DELTA_NAMES)
        self.assertEqual(roles['TEXT_LENGTH'],4)
        self.assertEqual(roles['DECLARED_TEXT'][cases.ROLES_DELTA_NAMES[-1]],'sampling.repeat_counter')
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            attn=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                 protocol='q4-combined',exercise=cases.ATTENTION_DELTA))
        self.assertEqual(tuple(attn['EXERCISES']),cases.ATTENTION_DELTA_NAMES)
        self.assertEqual(attn['TEXT_LENGTH'],4)
        self.assertEqual(tuple(route['EXERCISES']),ROUTE_NAMES)
        self.assertTrue(route['EP_ROUTES'] and route['COMBINED'] and route['ROUTE_WAVES'])
        self.assertEqual(set(state['EXERCISES'])|set(extra['EXERCISES'])|set(edge['EXERCISES'])|set(ROUTE_NAMES)|
                         set(text['EXERCISES'])|set(roles['EXERCISES'])|set(attn['EXERCISES']),set(worker.scope())-set(DECLARED)-set(worker.PATCH_NAMES))
        self.assertFalse((set(state['EXERCISES'])|set(extra['EXERCISES']))&set(text['EXERCISES']))
        self.assertFalse(set(state['EXERCISES'])&set(extra['EXERCISES']))
        self.assertNotIn('DCAT_DEDICATED_TASK',os.environ)

    def test_external_visual_controls_and_dispatch(self):
        from test_combined_trial import read_trial
        from tools.service_validation import visual_cases as cases, combined_trial, build_dedicated
        os.environ['DCAT_DEDICATED_DP']='isolated-q4-2x1'
        self.select(self.doc)
        exists=Path.exists
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            trial=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                  protocol='q4-combined',exercise=cases.VISUAL_DELTA))
        self.assertTrue(trial['VISUAL_DELTA'] and trial['BOUND'])
        self.assertEqual(tuple(trial['EXERCISES']),worker.PATCH_NAMES)
        self.assertFalse(set(trial['EXERCISES'])&set(trial['ORDER']))
        self.assertEqual(set(worker.PATCH_NAMES),set(trial['PATCH_PUBLIC']))
        self.assertNotIn('DCAT_DEDICATED_TASK',os.environ)
        self.assertTrue(all(worker.selected_local(n)=='visual' for n in worker.PATCH_NAMES))
        batches=cases.visual_batches()
        self.assertEqual(batches,[[0,1],[2,3],[4,5,6]])
        images=build_dedicated.fixtures()
        self.assertEqual(len(set(cases.visual_plan(images)['hashes'])),7)
        with self.assertRaisesRegex(ValueError,'DISTINCT'):
            cases.visual_plan(images[:-1]+images[:1])
        with self.assertRaisesRegex(ValueError,'INPUT_IDENTITY'):
            cases.visual_plan(images[:-1]+[dict(images[-1],sha256='0'*64)])
        done=[]
        for name in trial['EXERCISES']:
            for entry in ('dcat','dcatpfi-registry'):
                owner=dict(name=name,key=['run','tester',len(done)+1,name],owner='tester')
                done.append(dict(name=name,owner=owner,entry=entry,continued=True,audit=True))
                combined_trial.check_order(done,text=cases.VISUAL_DELTA_NAMES)
        for wrong in (done[1:],done[::-1],[*done[:-1],dict(done[-1],continued=False)]):
            with self.assertRaises(ValueError):
                combined_trial.check_order(wrong,text=cases.VISUAL_DELTA_NAMES)
        for extra in (dict(route_delta=True),dict(roles_delta=True),dict(model_file=None)):
            flags=dict(model_file='q4.model.json',bound_cycles=True,combined=True,visual_delta=True)
            with self.assertRaises(ValueError):
                build_dedicated.stage(None,None,**dict(flags,**extra))

    def test_normalization_worker_route_and_control(self):
        import asyncio
        import torch
        from test_text_plan_reuse import DedicatedRPC, NORMALIZE, batch
        from test_text_replica import MockCore
        from dcatpfi_tools.service_dedicated import PairedControl
        from dcatpfi_tools.service_control import grouped_recipe
        # Use the existing miniature tensor fixture. Recreate its inventories
        # and model identities before making any Worker transition.
        rpc=DedicatedRPC()
        self.addCleanup(rpc.doCleanups)
        rpc.setUp()
        os.environ.pop('DCAT_DEDICATED_TASK')
        selected=self.select(self.doc)
        original=MockCore.worker
        def observed(*args):
            row=original(*args)
            row['identity']['model_release']=selected.receipt
            return row
        case=rpc.case
        with patch.object(MockCore,'worker',observed):
            case.group(2)
        rpc.rpc._dcat_service_identity=case.ids[rpc.index]
        rpc.rpc.model_runner=rpc.runner=case.runners[rpc.index]
        from types import SimpleNamespace
        rpc.runner.encoder_cache=SimpleNamespace(encoder_outputs={},mm_features={})
        rpc.runner.reset_encoder_cache=lambda:None
        rpc.rpc._dcat_text=case.inv[rpc.index]
        rpc.rpc._dcat_combined_mode=True
        rpc.rpc._dcat_combined_names=worker.scope()
        rpc.grant(NORMALIZE)
        rows=case.review(NORMALIZE)
        class Control:
            single=False
            current=None
            combined=grouped=ep_temporary=True
            projection_names={n for n in worker.scope() if not worker.selected_local(n) and not worker.selected_route(n)}
            identity,owners,members,boots=case.ids,case.owners,case.rank,case.boots
            async def rpc(self,*_,**kw):
                return [dict(rank=r,sites={NORMALIZE:v}) for r,v in zip(self.members,rows)]
        self.assertFalse(grouped_recipe(Control(),NORMALIZE))
        selected_site=asyncio.run(PairedControl.resolve(Control(),[NORMALIZE]))[NORMALIZE]
        self.assertEqual(selected_site.get('permit'),rpc.data['permit'],selected_site.get('reason'))
        baseline=rpc.runner.execute_model(batch())[0]
        rpc.start()
        self.assertFalse(torch.equal(baseline,rpc.runner.execute_model(batch())[0]))
        query=rpc.rpc.dcat_service('status',dict(boots=case.boots))['report']
        self.assertEqual(query['readers'],1)
        self.assertEqual(rpc.stop(),query)
        self.assertTrue(torch.equal(baseline,rpc.runner.execute_model(batch())[0]))
        for generation,n in enumerate(('b3.row6.position_clip','b3.row22.position_row_swap',
                                       'b3.row30.norm_variance_over','b3.row30.norm_variance_under'),2):
            self.assertTrue(worker.selected_text(n))
            self.assertFalse(grouped_recipe(Control(),n))
            rpc.grant(n,generation)
            rpc.start()
            self.assertFalse(torch.equal(baseline,rpc.runner.execute_model(batch())[0]),n)
            observed=rpc.rpc.dcat_service('status',dict(boots=case.boots))['report']
            self.assertEqual(observed['readers'],1)
            self.assertEqual(rpc.stop(),observed)
            self.assertTrue(torch.equal(baseline,rpc.runner.execute_model(batch())[0]))
