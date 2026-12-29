"""Provenance must stop at stale binaries or ambiguous source definitions."""
import ast
import io
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from tools.service_validation.contract_trace import product
from tools.service_validation.implementation_map import Index, _symbol, locations, descriptor_digest


class MappingChecks(unittest.TestCase):
    def test_catalogue_modes(self):
        by_model=product()
        plans=locations()
        self.assertEqual(set(plans),{s['mode'] for d in by_model.values() for s in d.values()})
        self.assertNotEqual(plans['repeat_counter'],plans['exponential_noise'])
        self.assertNotEqual(plans['misdirect_k'],plans['misdirect_kv'])
        self.assertNotEqual(plans['shared_int8'],plans['requant_scale'])
        self.assertNotEqual(descriptor_digest(dict(gain=96)),descriptor_digest(dict(gain=96.0)))

    def test_nested_and_duplicate(self):
        tree=ast.parse('class Site:\n def read(self): pass\n def read(self): pass\n')
        for key in ('read','Site.read','Site'):
            with self.assertRaises(ValueError):
                _symbol(tree,key)

    def test_select_exact_function_or_reject_source_change(self):
        path='fault_injection/b3/service_example.py'
        body=b'class Site:\n    @staticmethod\n    def apply(x): return x\n'
        with tempfile.TemporaryDirectory() as d, ZipFile(io.BytesIO(),'w') as z:
            f=Path(d)/path
            f.parent.mkdir(parents=True)
            f.write_bytes(body)
            z.writestr(path,body)
            ok=Index(Path(d),z)
            key,=ok.references('example:Site.apply')
            self.assertEqual(ok.functions[key]['first'],2)
            self.assertEqual(ok.functions[key]['last'],3)
            with self.assertRaisesRegex(ValueError,'DUPLICATE_LOCATION'):
                ok.references('example:Site.apply example:Site.apply')
            f.write_bytes(body.replace(b'return x',b'return 0'))
            with self.assertRaisesRegex(ValueError,'SOURCE_DRIFT'):
                Index(Path(d),z).references('example:Site.apply')
            with self.assertRaisesRegex(ValueError,'ARCHIVE_UNIQUE'):
                Index(Path(d),z).references('absent:read')


class EntryReviewTests(unittest.TestCase):
    def setUp(self):
        from tools.service_validation.implementation_map import analysis,entry_index
        self.rows=[dict(row=i,scope_note='未开放') for i in range(1,42)]
        self.records={}
        self.views={}
        for model,descriptors in product().items():
            records=[dict(row=d['row'],public=d['public'],internal=d['name'],primitive=d['mode'],
                          semantic_version=d['semantic_version'],**analysis(model,d))
                     for d in descriptors.values()]
            self.records[model]=records
            self.views[model]=entry_index(model,records,self.rows)

    def test_named_candidates_and_distinct_causes(self):
        q,v=self.views['q4'],self.views['v41']
        for view in (q,v):
            self.assertEqual(set(view),set(map(str,range(1,42))))
            for row,public in [(2,'weight.requant_bias'),(9,'quant.saturation'),
                    (10,'quant.batch_scale_crowding'),(30,'norm.variance_over'),
                    (40,'kv.misdirect.in_block'),(41,'kv.tail_corruption')]:
                self.assertEqual(view[str(row)]['candidate_default'],public)
            self.assertTrue(view['33']['reason'])
            self.assertFalse(view['24']['automatic_substitution'])
            self.assertEqual(view['24']['preferred_mode'],'exponential_noise')
            variants=view['10']['commands'].values()
            self.assertEqual(len({d['primitive_id'] for d in variants}),2)
            self.assertEqual({d['gain'] for d in view['30']['commands'].values()},{64,1/64})
        self.assertIsNone(q['24']['candidate_default'])
        self.assertEqual(v['24']['candidate_default'],'sampling.exponential_noise')
        for view,cmd,version,default in ((q,'sampling.repeat_counter','3.0.0',False),
                                         (v,'sampling.exponential_noise','3.1.0',True)):
            item=view['24']
            self.assertEqual(set(item['commands']),{cmd})
            self.assertEqual(item['commands'][cmd]['semantic_version'],version)
            self.assertEqual(item['compatibility_name'],'sampling.noise_bias')
            self.assertEqual(item['alias_enable'],'sampling.exponential_noise')
            self.assertIs(item['alias_can_enable'],default)
        self.assertEqual({q['24']['current_primitive'],v['24']['current_primitive']},
                         {'repeat_counter','exponential_noise'})
        self.assertEqual(q['40']['commands']['kv.misdirect.previous_seed']['primitive_id'],
                         'misdirect_k_preserve_v')
        self.assertEqual(v['40']['commands']['kv.misdirect.previous_seed']['primitive_id'],'swap_joint_kv')
        self.assertEqual(q['2']['parameter']['value'],96)
        binding=q['2']['dedicated_binding']
        self.assertEqual(binding['operation']['parameter']['value'],6)
        self.assertEqual(binding['recovery'],'RESTART_REQUIRED')
        self.assertNotIn('dedicated_binding',v['2'])

    def test_ambiguous_alias_default_reader_and_recovery(self):
        from tools.service_validation.implementation_map import analysis,entry_index
        desc=product()['q4']['b3.row9.quant_saturation']
        for key,value in [('consumer','not-qmm'),('restore','skip'),('gain',1)]:
            with self.assertRaises(ValueError):
                analysis('q4',dict(desc,**{key:value}))
        records=self.records['q4']
        with self.assertRaisesRegex(ValueError,'ENTRY_DEFAULT_MISSING'):
            entry_index('q4',[v for v in records if v['primitive']!='shared_int8'],self.rows)
        records[-1]['entry']['historical_names'].append('QUANT.SATURATION')
        with self.assertRaisesRegex(ValueError,'ENTRY_ALIAS_CONFLICT'):
            entry_index('q4',records,self.rows)

    def test_literal_command_contracts_offline(self):
        import os
        from unittest.mock import patch
        from test_paired_commands import TASKS,bound,environment
        from dcatpfi_tools.service_paired_commands import render
        from tools.service_validation.implementation_map import check_paired_entries
        n=0
        for task in TASKS:
            with self.subTest(task=task),patch.dict(os.environ,environment(task),clear=True):
                commands=bound(task)
                data=render(commands)
                n+=check_paired_entries(data,commands,self.views['q4'])
                if task=='q4-dp-roles':
                    with self.assertRaisesRegex(ValueError,'ENTRY_EXPORT_IDENTITY'):
                        check_paired_entries(data,commands,self.views['v41'])
                commands[0]['recovery']='unreviewed'
                with self.assertRaisesRegex(ValueError,'ENTRY_EXPORTED_TASK_DRIFT'):
                    check_paired_entries(data,commands,self.views['q4'])
        self.assertEqual(n,44)


class InputReviewTests(unittest.TestCase):
    def test_primitive_inputs_include_unimplemented_requirements(self):
        import json
        from tools.service_validation.implementation_map import requirement_inputs,INPUT_AXES
        root=Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207'
        source=json.loads((root/'v4-blue-20261214/service20/causal-inputs.json').read_bytes())
        entries=requirement_inputs()
        self.assertEqual(set(entries),{item['row'] for item in source['rows']})
        for item in source['rows']:
            entry=entries[item['row']]
            self.assertTrue(entry['reason'])
            self.assertLessEqual(set(entry['required'] or []),set(INPUT_AXES))
            if item['source']['reference_status']=='INCOMPLETE_IDENTITY':
                self.assertEqual(entry['status'],'partial')
        self.assertEqual(entries[4]['required'],[])
        self.assertIsNone(entries[25]['required'])
        self.assertEqual(entries[27]['required'],entries[15]['required'])
        self.assertEqual(entries[38]['required'],['physical_mapping'])

    def test_variant_inputs_follow_the_actual_reader(self):
        from tools.service_validation.implementation_map import analysis
        axes={'valid_length','request_boundaries','request_identity',
              'position','physical_mapping','state_ownership'}
        def review(model,desc):
            needs=analysis(model,desc)['binding_inputs']
            required=needs['required']
            self.assertTrue(set(required)<=axes and len(required)==len(set(required)))
            self.assertTrue(needs['reason'])
            return set(required)
        both={m:{d['mode']:review(m,d) for d in descriptors.values()}
              for m,descriptors in product().items()}
        q,v=both['q4'],both['v41']
        self.assertEqual(q['saturation'],{'valid_length','physical_mapping'})
        self.assertEqual(q['shared_int8']-q['requant_scale'],{'request_boundaries','request_identity'})
        self.assertIn('request_boundaries',q['previous'])
        self.assertNotIn('state_ownership',q['image_previous'])
        self.assertIn('state_ownership',q['previous'])
        self.assertIn('position',q['mlp_rows'])
        for name in ('expert_overflow','router_round','local_int8_sum'):
            self.assertEqual(q[name],{'valid_length','physical_mapping'})
        for name in ('alias_lost_update','misdirect_kv','tail_column'):
            self.assertTrue({'request_identity','position','state_ownership'}<=q[name])
        self.assertNotIn('request_boundaries',q['output_inf'])
        self.assertIn('request_boundaries',v['output_inf'])
        self.assertIn('request_identity',q['repeat_counter'])
        self.assertNotIn('request_identity',v['exponential_noise'])


class SelectedReaderTests(unittest.TestCase):
    def test_dispatch_sites_are_separate(self):
        from tools.service_validation.implementation_map import selection_sources
        q = selection_sources('q4','q4-dp-queries','requant')
        s = selection_sources('v41','v41-batched-shared','requant')
        v = selection_sources('v41','v41-batched-routed','requant')
        self.assertEqual(q[0],s[0])
        self.assertEqual(q[0],v[0])
        self.assertIn('QsaProduction.qmm',q[2])
        self.assertIn('Session.matmul',s[2])
        self.assertIn('InputTrace.intercept',v[2])
        self.assertNotIn('ScaleRead',q[1]+s[1])
        self.assertNotIn('ProductionStep.consume',v[1]+s[1])

    def test_producer_dependencies_resolve_without_an_expert_or_swap_route(self):
        from tools.service_validation.implementation_map import _path, selection_sources
        from fault_injection.b3 import service_projection_plan as plan
        root=Path(plan.__file__).resolve().parents[2]
        ordinary=selection_sources('q4','q4-dp-queries','saturation')
        expert=selection_sources('q4','q4-ep-stack','saturation')
        self.assertEqual(ordinary[0],expert[0])
        self.assertEqual(ordinary[0],'!primitives:activation_quant')
        self.assertIn('ProductionStep._saturate_prefix',ordinary[1])
        self.assertIn('QsaProduction._spans',ordinary[2])
        self.assertNotIn('projection:transform_projection',ordinary[1])
        self.assertIn('projection:transform_projection',expert[1])
        self.assertNotIn('ProductionStep._saturate_prefix',expert[1])
        self.assertNotIn('QsaInputSwap',' '.join(ordinary))
        self.assertNotIn('qsa_production:',expert[2])
        self.assertNotIn('expert_packets:',ordinary[2])
        for item in ('projection_plan:installed','projection_binding:bind','qsa_input:readers_at',
                     'qsa_replicas:verify_sites','qsa_production:QsaProduction.qmm'):
            self.assertIn(item,ordinary[2].split())
        # Use only the two selected call chains. This is not a wheel attestation.
        with ZipFile(io.BytesIO(),'w') as archive:
            for path in sorted({_path(r.split(':')[0]) for r in ' '.join(ordinary+expert).split()}):
                archive.writestr(path,(root/path).read_bytes())
            index=Index(root,archive)
            for refs in ordinary+expert:
                self.assertTrue(index.references(refs))

    def test_paired_selection_reuses_the_linear_references_once(self):
        import os
        from unittest.mock import patch
        from test_paired_commands import bound,environment
        from tools.service_validation.paired_binding import operator_path
        from fault_injection.b3 import service_projection_plan as plan
        root=Path(plan.__file__).resolve().parents[2]
        # Materialize only the files requested by the real reference resolver.
        with ZipFile(io.BytesIO(),'w') as archive:
            class Selected(Index):
                def module(self,path):
                    if path not in archive.namelist():
                        archive.writestr(path,(root/path).read_bytes())
                    return super().module(path)
            index=Selected(root,archive)
            for task in ('q4-dp-queries','q4-dp-scales','q4-dp-persistent'):
                with patch.dict(os.environ,environment(task),clear=True):
                    for row in bound(task):
                        context=operator_path(index,{'functions':{}},row)['context']
                        for suffix in ('.QsaProduction.project','.separate_layers'):
                            self.assertEqual(sum(k.endswith(suffix) for k in context),1)
                        compact=any(k.endswith('._saturate_prefix') for k in context)
                        self.assertEqual(compact,row['operation']['mode']=='saturation')

    def test_only_matching_arithmetic_and_recovery(self):
        from tools.service_validation.implementation_map import selection_sources
        wp = selection_sources('q4','q4-ep-w13-snapshots','weight_scale')
        w = selection_sources('q4','q4-dp-persistent','weight_scale')
        self.assertIn('PairScale._scale_target',wp[0])
        self.assertNotIn('persistent_write:linear_target',wp[0])
        self.assertIn('persistent_write:linear_target',w[0])
        self.assertIn('PairScale.local',wp[1])
        b=selection_sources('v41','v41-snapshots','weight')
        self.assertIn('persistent_write:Offset.target',b[0])
        for scope in (wp,w,b):
            self.assertIn('PersistentOperands.verify_undo',scope[1])
            self.assertIn('~dedicated:release_decision',scope[1])
            self.assertIn('~dedicated:check_recovery_group',scope[1])
        self.assertNotIn('PairScale',w[0])
        self.assertIn('SnapshotSet.restore',wp[1])
        self.assertIn('GatherReads.gmm',wp[2])
        self.assertNotIn('ScaleRead.invoke',wp[1])
        q = selection_sources('q4','q4-ep-stack','shared_int8')
        self.assertIn('shared_codes',q[0])
        self.assertIn('shared_packet',q[1])
        self.assertNotIn('RoutedBatch.encode',q[1])
        self.assertNotIn('SnapshotSet',q[1])
        self.assertIn('ReaderStep._deliver',selection_sources('q4','qsa-boundary','previous')[1])
        self.assertEqual('expert_packets:previous_call',
                         selection_sources('v41','v41-shared-inputs','previous')[0])

    def test_unknown_branch_is_not_a_generic_reader(self):
        from tools.service_validation.implementation_map import selection_sources
        for args in [('q4','v41-snapshots','weight'), ('q4','unseen','requant'),
                     ('v41','v41-batched-shared','weight'), ('q4','q4-ep-w13-snapshots','weight'),
                     ('q4','qsa-boundary','image_previous'), ('v41','v41-shared-snapshots','transfer')]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                selection_sources(*args)
