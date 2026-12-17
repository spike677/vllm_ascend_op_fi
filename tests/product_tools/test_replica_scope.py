import unittest
from unittest.mock import patch

from replica_scope import reconcile
from static_image import read_only_args


class Scope(unittest.TestCase):
    def test_cannot_mix_catalogue_and_build(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from replica_scope import summarize
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            for filename,data in [('field-readiness43.json',{}),('catalogue-dev43.json',{'public':{}}),
                                  ('build-dev45.json',{'sha256':'wheel-A'}),
                                  ('catalogue-dev45.json',{'public':{},'build':'wheel-B'})]:
                (base/filename).write_text(json.dumps(data),encoding='utf8')
            notes=base/'notes.csv'
            notes.write_text('model',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'BUILD_MISMATCH'):
                summarize(base,notes,build='dev45')
            for bad in ('dev','dev0/xx','dev４５','45'):
                with self.assertRaisesRegex(ValueError,'INVALID_BUILD'):
                    summarize(base,notes,build=bad)

    def test_parser_reference_does_not_import_image_probe(self):
        import subprocess
        import sys
        from pathlib import Path
        root=Path(__file__).resolve().parents[2]
        code="""import sys
sys.path.insert(0,sys.argv[1])
from tools.service_validation.static_image import read_only_args
args=read_only_args(False,True,development=True)
assert args[args.index('--tensor-parallel-size')+1]=='1'
assert 'tp8_preflight21' not in sys.modules
"""
        subprocess.run([sys.executable,'-I','-B','-S','-c',code,str(root)],check=True,timeout=20)

    def test_no_duplicates_in_reference(self):
        from dcatpfi_tools import service_discovery as view
        for v in (False,True):
            for multiple in (False,True):
                args=read_only_args(v,multiple)
                self.assertEqual(args[args.index('--tensor-parallel-size')+1],
                                 '2' if multiple and not v else '8')
                flags=[key for key in args if key.startswith('--')]
                self.assertEqual(len(flags),len(set(flags)))
                self.assertEqual('--enable-expert-parallel' in flags,v or multiple)
                if multiple:
                    self.assertEqual([args[args.index(k)+1] for k in [
                        '--data-parallel-size','--data-parallel-size-local']],['2','2'])
                self.assertIn(view.WORKER,args)
                self.assertIn(view.MIDDLEWARE,args)
                self.assertNotIn('dcatpfi_service',args)

    def test_coverage_and_drift(self):
        base=[dict(row=i,active_rule={'condition':'preserved'},entries=[]) for i in range(1,42)]
        entry=dict(recipe='recipe',version='1',consumer_required='reader',adapter='a',name='public',
                   historical_windows=['old'])
        base[0]['entries'].append(entry)
        inventory={'rows':base}
        notes={'public':{'模型':'v41','库行':'1','模型复核':'key','关键判据':'test','首要工作':'site'}}
        contract=dict(name='recipe',semantic_version='1',consumer='reader',adapter_version='a',row=1)
        old={'public':dict(semantic=contract,profiles={'v41':{}},implementation='previous')}
        new={'public':dict(old['public'],implementation='next')}
        def run():
            return reconcile('v41',inventory,old,new,'next',notes)
        result=run()
        self.assertEqual(result['variant_count'],1)
        self.assertFalse(result['qualified'])
        with patch.dict(entry,version='2'),self.assertRaisesRegex(ValueError,'MAPPING_DRIFT'):run()
        with patch.dict(new['public'],semantic=dict(contract,mode='new')),self.assertRaisesRegex(ValueError,'CONTRACT'):run()
        with patch.dict(inventory,rows=base[1:]),self.assertRaisesRegex(ValueError,'MATRIX'):run()
        base[1]['entries'].append(entry)
        with self.assertRaisesRegex(ValueError,'DUPLICATE_NAME'):run()

    def test_combined_output_needs_complete_named_results(self):
        from tools.service_validation.field_readiness import variant_test_receipt
        names=['test_alpha','test_beta']
        data=''.join(f'{n} (<run_path>.LocalVariant.{n}) ... ok\n' for n in names)
        data+='\n------\nRan 2 tests in 0.123s\n\nOK\n'
        marker='LOCAL_VARIANTS_PASS 2\n'
        def verify(report):
            return variant_test_receipt((report+'Framework plugins [x]\n').encode(),names)
        self.assertFalse(verify(data+marker)['interleaved'])
        mixed=data.replace('test_beta) ... ','test_beta) ... '+marker)
        self.assertTrue(verify(mixed)['interleaved'])
        for bad in (mixed+marker,data,mixed.replace('ok','FAIL',1),mixed.replace('test_alpha','test_beta'),
                    mixed.replace('OK','OK (skipped=1)'),mixed.replace('Ran 2','Ran 1'),
                    data.replace('ok','o'+marker+'k',1)):
            with self.assertRaises(ValueError):
                verify(bad)

    def test_development_map_requires_actual_installed_contract_and_review(self):
        from replica_scope import development_rows
        base=[dict(row=i,reviewed_rule={},variants=[]) for i in range(1,42)]
        v=dict(name='test',recipe='recipe',version='version',adapter='adapter',reader='reader')
        base[6]['variants'].append(v)
        note={'变体':'test','库行':'7','适配器':'adapter','声明读者，待实测':'reader',
              'TP1复核分类':'review','本轮复核重点':'check'}
        contract=dict(row=7,name='recipe',semantic_version='version',adapter_version='adapter',consumer='reader')
        installed={'recipe':contract}
        result=development_rows(base,[note],installed)
        self.assertFalse(result[6]['variants'][0]['execution_proven'])
        for notes,catalogue in [([],installed),([note,note],installed),([note],{}),
                                ([note],dict(installed,extra=contract)),
                                ([dict(note,库行='13')],installed),
                                ([note],dict(recipe=dict(contract,consumer='other')))]:
            with self.assertRaises(ValueError):
                development_rows(base,notes,catalogue)
        with self.assertRaises(ValueError):
            development_rows(base[:-1],[note],installed)

    def test_dp2_and_single_engine_evidence_are_distinct(self):
        from copy import deepcopy
        from tools.service_validation.field_readiness import inspect_static
        files = ['dcatpfi_tools.service_discovery','dcatpfi_tools.service_encoder',
                 'dcatpfi_tools.service_replicas','dcatpfi_tools.service_transition_evidence',
                 'fault_injection.b3.service_visual_site','fault_injection.b3.service_worker']
        sections={'x':'actual'}
        sources={'vllm.v1.engine.core_client':'c','vllm.distributed.parallel_state':'s'}
        proof=dict(plugin=False,control_started=False,trial=False,devices_used=False,loaded_model=False,
                   qualified=False,actual_field_parameters_verified=False,actual_routing_proven=False,
                   wheel='new',image='A2',framework_plugins=['ascend'],scope='static',cfe=1,
                   argv=read_only_args(False,True),parsed={'source':'fixture'},
                   roles=dict(public=sections,bound=False,files={'file':dict(matched=True)}),
                   software={name:'same' for name in files},
                   dp2=dict(dp=2,tp=2,ep_expected=4,ep_observed=None,
                            sources=sources,engine_invoked=False,lb_proven=False,
                            weight_revision_proven=False))
        def inspect(data, fingerprints):
            installed={name.replace('.','/')+'.py':'same' for name in files}
            return inspect_static(data,'A2','new',sections,installed,False,dp2_sources=fingerprints)
        self.assertFalse(inspect(proof,sources)['runtime_dispatch'])
        with self.assertRaisesRegex(ValueError,'UNEXPECTED_DP2'):inspect(proof,None)
        with self.assertRaisesRegex(ValueError,'DP2_SOURCE'):inspect(proof,dict(sources,extra='e'))
        for k,v in [('tp',8),('ep_observed',4),('engine_invoked',True),('lb_proven',True)]:
            changed=deepcopy(proof)
            changed['dp2'][k]=v
            with self.subTest(field=k),self.assertRaises(ValueError):inspect(changed,sources)
        dev=deepcopy(proof)
        dev.update(argv=read_only_args(False,True,development=True))
        dev['dp2'].update(development_only=True, tp=1, ep_expected=2, port=18001,
                          executor='mp', effective_sp=None, capacity_proven=False)
        with self.assertRaisesRegex(ValueError,'DEVELOPMENT_SCOPE'):
            inspect(dev,sources)
        files_sha = {name.replace('.','/')+'.py':'same' for name in files}
        def review(dev, model=False):
            return inspect_static(dev,'A2','new',sections,files_sha,model,dp2_sources=sources,development=True)
        self.assertFalse(review(dev)['runtime_dispatch'])
        for key,val in [('tp', True),('ep_expected',4),('capacity_proven',True),('effective_sp',False)]:
            with patch.dict(dev['dp2'],{key:val}),self.assertRaises(ValueError):
                review(dev)
        with self.assertRaises(ValueError):
            review(dev,True)
        for v,multiple in [(False,False),(True,True)]:
            with self.assertRaises(ValueError):
                read_only_args(v,multiple,development=True)
        with patch.dict(dev,argv=dev['argv']+['--tensor-parallel-size','2']),self.assertRaises(ValueError):
            review(dev)
        proof['argv']=read_only_args(False,False)
        with self.assertRaisesRegex(ValueError,'DP2_ARGUMENT'):inspect(proof,sources)
