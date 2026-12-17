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
        proof['argv']=read_only_args(False,False)
        with self.assertRaisesRegex(ValueError,'DP2_ARGUMENT'):inspect(proof,sources)
