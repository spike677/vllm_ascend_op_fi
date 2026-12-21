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
