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
        self.assertEqual(len(worker.scope()),8)
        self.assertEqual(sum(map(worker.selected_text,worker.scope())),1)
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
        self.assertEqual([r['task'] for r in rows].count('q4-dp-text'),1)
        self.assertEqual(summary['actions'],24)
        self.assertEqual({r['public'] for r in rows},
                         {'quant.saturation','quant.activation_requant','quant.batch_scale_crowding',
                          'quant.scale_overestimate','projection.input_buffer_swap','quant.rounding_bias',
                          'quant.scale_transfer_corruption','norm.output_gain'})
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
        os.environ.pop('DCAT_DEDICATED_TASK')
        release=self.select(self.doc).receipt
        original=case.ids
        for identity in original:
            identity['model_release']=release
        # Bind the text sites *after* pinning the selected manifest. Source
        # geometry happens to agree, but an installed resource has its own digest.
        case.inv=[adapter.Inventory(r,x) for r,x in zip(case.runners,original,strict=True)]
        norm_sites=case.review(NORMALIZE)
        view=field.apis[0]
        view['model_release']=release
        rows=commands.records(set(service_public_names(model='q4')))
        plan=dict(task='model.1',model_release=release)
        # Independently model all declared operations on one synthetic boot. The
        # miniature projection/text fixtures supply the per-operator facts.
        for member,text,identity,site in zip(view['identity'],case.ids,view['sites'],
                                            norm_sites,strict=True):
            member.update(runtime=text['runtime'],model_release=release)
            site['witness']=adapter._witness(member,site)
            identity['sites']={NORMALIZE:site}
        self.enterContext(patch.object(fixture.scope,'installed',side_effect=fixture.release))
        self.enterContext(patch('fault_injection.b3.service_projection_plan.installed',
                                side_effect=fixture.release))
        for row in rows:
            name=row['internal']
            if name==NORMALIZE:
                continue
            samples=facts(name).case.view['sites']
            for x,item,source in zip(view['identity'],view['sites'],samples,strict=True):
                rec=source['sites'][name]
                for role in ('qsa','expert'):
                    loc=rec[role]
                    loc['witness']=location_identity(x,loc['site'],loc['method'],loc['ownership'],
                        dict(ticket=loc['ticket'],dispatch=loc['dispatch']))
                rec['witness']=rec['binding']=fixture.scope._proof(rec,x)
                item['sites'][name]=rec
        def review(snapshot):
            return entry.startup(snapshot,rows,plan,run=field.run_id,installed='b'*64,
                                 expected=field.expected)
        result=review(view)
        self.assertEqual(len(result['entries']),8)
        self.assertEqual(len(result['members']),4)
        self.assertFalse(result['write_permitted'] or result['consumption_proven'])
        self.assertEqual(result['entries']['norm.output_gain']['protocol'],'q4-dp-text')
        for mutate in (lambda v:v['sites'].pop(),lambda v:v['identity'][1].update(boot='other'),
                       lambda v:v['identity'][2].pop('model_release'),
                       lambda v:v['sites'][1]['sites'].pop(NORMALIZE),
                       lambda v:v['sites'][2]['sites'][NORMALIZE].update(permit='stale'),
                       lambda v:v['sites'][0]['sites'][NORMALIZE]['dispatch'].update(manifest='0'*64),
                       lambda v:v['sites'][3]['sites'][name].pop('expert')):
            snapshot=deepcopy(view)
            mutate(snapshot)
            with self.assertRaises((KeyError,ValueError)):
                review(snapshot)

    def test_declared_projection_cycles(self):
        from test_combined_modes import replay
        from dcatpfi_tools import service_combined as bridge
        from test_combined_session import scope,release
        from types import SimpleNamespace
        self.select(self.doc)
        control,bundles,sessions,denials=replay(self.dir)
        self.assertTrue(all(item['refused'] and item['binding'] is None for item in denials))
        self.assertEqual([n for _,n in sessions],[*bridge.names(),bridge.saturation()])
        self.enterContext(patch.object(scope,'installed',side_effect=release))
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
            self.assertEqual(proof['effective_tokens'],3)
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

    def test_blue_order_unmodified_arguments(self):
        from test_combined_trial import read_trial
        from tools.service_validation import visual_cases as cases
        os.environ['DCAT_DEDICATED_DP']='isolated-q4-2x1'
        self.select(self.doc)
        exists=Path.exists
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            state=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                 protocol='q4-combined',exercise=cases.BOUND_CYCLES))
        self.assertEqual(state['EXERCISES'],[cases.BOUND_NAMES[0],state['NORM'],*cases.BOUND_NAMES[1:]])
        self.assertEqual(set(state['EXERCISES']),set(worker.scope())-set(cases.QUANT_NAMES))
        with patch.object(Path,'exists',lambda p:p==Path('/trial/q4.model.json') or exists(p)):
            extra=read_trial(dict(model='q4',operation='dedicated-visual',api_count=1,
                                  protocol='q4-combined',exercise=cases.QUANT_DELTA))
        self.assertEqual(tuple(extra['EXERCISES']),cases.QUANT_NAMES)
        self.assertEqual(set(state['EXERCISES'])|set(extra['EXERCISES']),set(worker.scope()))
        self.assertFalse(set(state['EXERCISES'])&set(extra['EXERCISES']))
        self.assertNotIn('DCAT_DEDICATED_TASK',os.environ)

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
            projection_names=set(worker.scope())-{NORMALIZE}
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
