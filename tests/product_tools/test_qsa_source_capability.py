"""File provenance must not authorize or disqualify a live QSA reader."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import test_qsa_replicas as fixture
from fault_injection.b3 import service_qsa_input as inputs, service_qsa_replicas as replica


class ReaderCapability(unittest.TestCase):
    def setUp(self):
        self.case = fixture.Replicas()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.modules = {name: NS() for name in (inputs.QSA, *inputs.SOURCES)}
        self.enterContext(patch.dict(sys.modules, self.modules))
        self.enterContext(patch.object(replica.local, 'review_sources', inputs.review_sources))
        self.path = Path(self.enterContext(TemporaryDirectory())) / 'qsa.py'
        self.modules[inputs.QSA].__file__ = str(self.path)

    def test_transient_and_snapshot_do_not_vote_on_source(self):
        for cohort, layers in ((replica.TRANSIENT, None), (replica.local.PERSISTENT, (3, 19))):
            group = []
            for rank in self.case.owners.members:
                self.path.write_text('pass' + '  # patched' * rank)
                _, inv = self.case.make(rank, cohort, weight_layers=layers)
                group.append(inv)
            for name in cohort:
                with self.subTest(name=name):
                    rows = [inv.discovery([name], self.case.rig.boots)[name] for inv in group]
                    self.assertTrue(all(r['reason'] == 'ValueError SERVICE_READ_ONLY' for r in rows))
                    self.assertTrue(all(inputs.QSA in r['upstream']['unverified'] for r in rows))
                    self.assertNotEqual(*[r['upstream']['measured'][inputs.QSA] for r in rows])
                    ids = [inv.identity for inv in group]
                    selected = layers if name in replica.WEIGHTS else None
                    def audit(sites):
                        return replica.verify_sites(sites, self.case.owners, ids, name,
                                                    weight_layers=selected)
                    proof = audit(rows)
                    altered = deepcopy(rows)
                    altered[0]['upstream']['measured'][inputs.QSA] = None
                    self.assertEqual(proof, audit(altered))
                    altered[-1]['dispatch']['readers'][0]['index'] = 'other'
                    with self.assertRaises(ValueError):
                        audit(altered)
                    if selected is not None:
                        missing = deepcopy(rows)
                        for site in missing:
                            del site['dispatch']['recovery']
                        with self.assertRaisesRegex(ValueError, 'QSA_REPLICA_RECOVERY'):
                            audit(missing)

    def test_changed_method_operator_and_generation_still_refused(self):
        for cohort, layers in ((replica.TRANSIENT, None), (replica.local.PERSISTENT, (3,))):
            rig, inv = self.case.make(0, cohort, weight_layers=layers)
            for name in set(cohort) - set(replica.local.NAMES):
                def probe():
                    inv.resolve(name, self.case.rig.boots)
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, 'SERVICE_READ_ONLY'):
                        probe()
                    for op in ('npu_dynamic_quant', 'npu_quant_matmul'):
                        with patch.object(rig.ops, op, None), self.assertRaisesRegex(ValueError, 'QSA_OPERATOR_'):
                            probe()
                    scheme = rig.layers[0][1].quant_method.quant_method
                    with patch.object(scheme, 'apply', lambda layer, x: None), \
                            self.assertRaisesRegex(ValueError, 'QSA_PRODUCER_CHANGED'):
                        probe()
                    with patch.object(inv, 'epoch', 'stale'), self.assertRaisesRegex(ValueError, 'GENERATION'):
                        probe()

    def test_live_single_site_and_frozen_source_replay_are_distinct(self):
        class Layer:
            def forward(self):
                raise AssertionError('discovery executed the layer')
        class Scheme:
            act_quant_type = torch.int8
            def apply(self, layer, x):
                raise AssertionError('discovery executed QMM')
            prepare_input_for_overlap = apply
        class Method:
            apply = Scheme.apply
            def __init__(self):
                self.quant_method = Scheme()
        owner = Layer()
        owner.fuse_indexer_projection = False
        owner.indexer = Layer()
        main = owner.qkv_proj = NS(weight=torch.ones(2), quant_method=Method())
        side = owner.indexer.index_qk_proj = NS(weight=torch.ones(2), quant_method=Method())
        runner = NS(model=NS(get_submodule=lambda path: owner if path == inputs.OWNER else None))
        cap, prep, hw, quant, methods, upstream = [self.modules[n] for n in inputs.SOURCES]
        hw.HardwareCapability = NS(QWEN4EXP_QSA_HOTPATH=1)
        cap.get_current_hardware_profile = hw.get_current_hardware_profile = lambda: NS(supports=lambda _: True)
        cap.use_qsa_hotpath = lambda: True
        prep.prepare_qsa_dynamic_quant = lambda: None
        prep.can_share_qsa_quant_input = prep.can_reuse_qsa_dynamic_quant = lambda *_: True
        methods.AscendLinearMethod = Method
        quant.AscendW8A8DynamicLinearMethod = Scheme
        module = sys.modules[Layer.__module__]
        exports = dict(AscendQwen4ExpQSAAttention=Layer, AscendQSAIndexer=Layer, upstream_qsa=upstream,
                       use_qsa_hotpath=cap.use_qsa_hotpath, PreparedLinearInput=tuple, **vars(prep))
        with patch.dict(sys.modules, {inputs.QSA: module}), patch.dict(vars(module), exports):
            with self.assertRaisesRegex(ValueError, 'QSA_SOURCE_UNREVIEWED'):
                inputs.review_sources()
            plan = inputs.inspect_readers(runner, main)
            plan.current()
            self.assertIn(inputs.QSA, plan.upstream['unverified'])
            self.assertFalse(plan.describe()['entry_observed'])
            self.assertEqual(plan.describe(), replace(plan, upstream=None).describe())
            self.assertNotIn('branch', plan.describe())
            self.assertNotIn('qsa', plan.describe())
            with patch.object(owner.indexer, 'forward', owner.forward), \
                    self.assertRaisesRegex(ValueError, 'QSA_ENTRY_CHANGED'):
                replace(plan, upstream=None).current()
            with patch.object(Scheme, 'prepare_input_for_overlap', lambda self, x, layer: None), \
                    self.assertRaisesRegex(ValueError, 'QSA_CALL_prepare_input_for_overlap'):
                inputs.readers_at(runner, main, inputs.OWNER, inputs.review_sources({}))
            with patch.object(side, 'weight', main.weight), self.assertRaisesRegex(ValueError, 'QSA_READER_ALIAS'):
                inputs.inspect_readers(runner, main)
            with patch.object(owner, 'fuse_indexer_projection', True), \
                    self.assertRaisesRegex(ValueError, 'FUSED_INDEX_SLICE'):
                inputs.inspect_readers(runner, main)
            with patch.object(owner.indexer, 'forward', owner.forward), \
                    self.assertRaisesRegex(ValueError, 'QSA_ENTRY_CHANGED'):
                inputs.inspect_readers(runner, main)
