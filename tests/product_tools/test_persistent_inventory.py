"""The ordinary W8 inventory must not depend on the EP discovery order."""
from unittest import TestCase
from unittest.mock import patch

from dcatpfi_tools import service_combined as host, service_discovery
from fault_injection.b3 import service_persistent_spec as specs
from fault_injection.b3 import service_qsa_replicas as qsa
import test_combined_scale_startup as startup


class InventoryOrder(TestCase):
    def setUp(self):
        self.fixture = startup.ScaleStartup()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.worker = self.fixture.workers[0]
        self.names = (specs.SCALE_NAME, specs.WEIGHT_NAME)

    def test_scale_first_reuses_the_complete_table(self):
        init = qsa.Inventory.__init__
        with patch.object(specs, 'PERSISTENT_NAMES', self.names), \
             patch.object(qsa.Inventory, '__init__', autospec=True, side_effect=init) as builds, \
             patch.object(service_discovery, 'projection_sites', wraps=service_discovery.projection_sites) as scan:
            first = host.persistent_startup(self.worker)
            self.assertEqual(tuple(first), self.names)
            self.assertEqual([row.get('reason') for row in first.values()], [None, None])
            self.assertEqual(first[specs.SCALE_NAME], self.fixture.group.rows[0])
            self.assertNotEqual(first[specs.SCALE_NAME]['binding'], first[specs.WEIGHT_NAME]['binding'])
            pairs = self.worker._dcat_persistent[1]
            self.assertIs(pairs[specs.SCALE_NAME][0].linear, pairs[specs.WEIGHT_NAME][0].linear)
            self.assertEqual(first, host.persistent_startup(self.worker))
            self.assertEqual((scan.call_count, builds.call_count), (1, 1))

    def test_scale_only_then_joint_rebuild_matches_both_orders(self):
        with patch.object(specs, 'PERSISTENT_NAMES', (specs.SCALE_NAME,)):
            single = host.persistent_startup(self.worker)
            old = self.worker._dcat_persistent[1][specs.SCALE_NAME][0].linear
            self.assertEqual(set(old.targets), {specs.SCALE_NAME})
            self.assertEqual(tuple(single), (specs.SCALE_NAME,))
        with patch.object(specs, 'PERSISTENT_NAMES', self.names):
            joint = host.persistent_startup(self.worker)
            saved = self.worker._dcat_persistent
            new = saved[1][specs.WEIGHT_NAME][0].linear
            self.assertIsNot(new, old)
            self.assertEqual(set(new.targets), set(self.names))
            self.assertIs(saved[1][specs.SCALE_NAME][0].linear, new)
            self.assertEqual(single[specs.SCALE_NAME], joint[specs.SCALE_NAME])
            for name, row in joint.items():
                self.assertEqual(row, saved[1][name][0].receipt())
                self.assertEqual(row['boot'], self.worker._dcat_producers.epoch)
                self.assertEqual(row['qsa']['dispatch']['geometry']['layers'],
                                 sorted(i for role, i in new.cache.logical if role == 'qkv'))
        with patch.object(specs, 'PERSISTENT_NAMES', self.names[::-1]):
            self.assertEqual(host.persistent_startup(self.worker), joint)
            self.assertIs(self.worker._dcat_persistent, saved)

    def test_stale_layer_filter_cannot_supply_a_complete_weight_table(self):
        first = host.persistent_startup(self.worker)
        old = self.worker._dcat_persistent
        owner, pairs, (names, (cohort, layers)) = old
        self.assertGreater(len(layers), 1)
        # Simulate a cached subset while retaining an otherwise valid owner.
        self.worker._dcat_persistent = owner, pairs, (names, (cohort, layers[:-1]))
        second = host.persistent_startup(self.worker)
        self.assertEqual(second, first)
        self.assertIsNot(self.worker._dcat_persistent[1], pairs)
        self.assertEqual(self.worker._dcat_persistent[2], old[2])
        self.assertIsNot(self.worker._dcat_persistent[1][specs.WEIGHT_NAME][0].linear,
                         pairs[specs.WEIGHT_NAME][0].linear)

    def test_no_in_place_expansion_during_a_binding_or_boot_change(self):
        with patch.object(specs, 'PERSISTENT_NAMES', (specs.SCALE_NAME,)):
            host.persistent_startup(self.worker)
        original = self.worker._dcat_persistent
        for change in (patch.object(self.worker, '_dcat_binding', object(), create=True),
                       patch.object(self.worker._dcat_producers, 'epoch', 'stale')):
            with change:
                stale = host.persistent_startup(self.worker)
                self.assertEqual({row.get('reason') for row in stale.values()}, {'COMBINED_SCALE_STALE'})
                self.assertIs(self.worker._dcat_persistent, original)

    def test_missing_routed_binding_is_local_to_its_contract(self):
        original = host.ScalePair.receipt
        for worker, missing, other in zip(self.fixture.workers, self.names, reversed(self.names)):
            def read(pair):
                if pair.name == missing:
                    raise ValueError('MISSING_OWNER')
                return original(pair)
            with self.subTest(name=missing), patch.object(specs, 'PERSISTENT_NAMES', self.names), \
                    patch.object(host.ScalePair, 'receipt', read):
                result = host.persistent_startup(worker)
                self.assertIn('MISSING_OWNER', result[missing]['reason'])
                self.assertIsNone(worker._dcat_persistent[1][missing][0])
                self.assertEqual(result[other]['name'], other)
                self.assertEqual(result, host.persistent_startup(worker))

    def test_missing_weight_selection_preserves_independent_scale(self):
        init = qsa.Inventory.__init__
        def build(inventory, *args, **kwargs):
            if kwargs['weight_layers'] is not None:
                raise ValueError('CODE_RANGE')
            init(inventory, *args, **kwargs)
        with patch.object(qsa.Inventory, '__init__', build):
            result = host.persistent_startup(self.worker)
        self.assertIn('CODE_RANGE', result[specs.WEIGHT_NAME]['reason'])
        self.assertEqual(result[specs.SCALE_NAME], self.fixture.group.rows[0])
        self.assertEqual(result, host.persistent_startup(self.worker))
