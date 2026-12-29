"""Batch 1. Synthetic CPU fixtures, no accelerator or field qualification."""
import ast
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from fault_injection.b3 import service_catalogue as catalogue, service_model_manifest as model


class Inventory(unittest.TestCase):
    def setUp(self):
        from test_declared_service import Declared
        case = Declared()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.case = case
        self.release = case.select(case.doc)

    def commands(self):
        from dcatpfi_tools import service_paired_commands as commands
        return commands.records(set(commands.service_public_names(model='q4')))

    def test_disjoint_inventory(self):
        c = catalogue
        self.assertEqual((c.JOINT_ONLY, c.OFFLINE_ONLY, c.OUT_OF_SCOPE),
                         ({2, 21}, {33, 34, 35}, {1, 4, 5, 8, 25, 27, 29, 36}))
        rows = self.commands()
        self.assertEqual(len(c.ROLES), 18)
        self.assertEqual({r['role'] for r in rows}, {role.key for role in c.ROLES})
        self.assertEqual([len(rows), len({i for r in rows for i in r['rows']})], [33, 28])
        for entry in ('registry', 'dcat'):
            self.assertEqual(len({tuple(cmd) for r in rows for cmd in r[entry].values()}), 99)
        image = next(item for item in rows if item['internal'] == c.PATCH_PRECISION)
        self.assertEqual(image['rows'], [16, 20, 32])
        with self.assertRaisesRegex(ValueError, 'PRECISION_ROLE'):
            c.check_precision_ledger([dict(r, rows=[16]) if r is image else r for r in rows])
        spec = c.CONTRACTS[rows[0]['internal']]
        with self.assertRaisesRegex(ValueError, 'SERVICE_ROLE'):
            replace(spec, role=replace(spec.role))
        for broken in (rows[:-1], rows + [rows[-1]]):
            with self.assertRaisesRegex(ValueError, 'PRECISION_LEDGER'):
                c.check_precision_ledger(broken)
        for key, wrong in [('role', 'scanner_slot'), ('registry', rows[1]['registry']),
                           ('dcat', {}), ('task', 'q4-dp-cache'), ('target_filter', {'layers': '2'})]:
            with self.assertRaisesRegex(ValueError, 'PRECISION_'):
                c.check_precision_ledger([dict(rows[0], **{key: wrong}), *rows[1:]])

    def test_formal_manifest_has_no_task_override(self):
        from dcatpfi_tools import service_dedicated_worker as worker
        self.assertIsNone(worker._archive.get())
        expected = self.commands()
        for old in ('q4-dp-cache', 'q4-ep-routes', 'unknown'):
            with patch.dict(os.environ, DCAT_DEDICATED_TASK=old):
                self.assertIs(model.service(check_request=True), self.release)
                self.assertEqual(self.commands(), expected)
                self.assertEqual(set(worker.scope()), {r['internal'] for r in expected})
                self.assertEqual({r['task'] for r in expected}, {'model.1'})
        self.case.file.write_bytes(b'{}')
        model._pin.cache_clear()
        with self.assertRaisesRegex(ValueError, 'DIGEST'):
            self.commands()

    def test_discovery_uses_actual_port(self):
        from dcatpfi_tools.service_ep_scale_preflight import operation, preflight_payload
        from dcatpfi_tools.service_replicas import capture_id
        run = '0' * 32
        worker = NS()
        front = dict(run=run, profile='q4', port=32101, api_count=1)
        with patch('dcatpfi_tools.service_ep_scale_preflight.launch', return_value=run):
            raw = dict(names=['foo'], discovery_port=front['port'])
            self.assertEqual(preflight_payload(worker, 'resolve', raw), dict(names=['foo']))
            self.assertEqual(operation(run, 'startup', worker._dcat_discovery_port), capture_id(front, 'startup'))
            for port in (32102, None, True):
                with self.assertRaisesRegex(ValueError, 'EP_DISCOVERY_PORT'):
                    preflight_payload(worker, 'resolve', dict(raw, discovery_port=port))

    def test_legal_loopback_ports(self):
        from dcatpfi_tools import service_dedicated as service
        args = NS(tensor_parallel_size=2, data_parallel_size=2, data_parallel_size_local=2,
                  pipeline_parallel_size=1, load_format='auto', host='127.0.0.1',
                  enforce_eager=True, enable_expert_parallel=True, api_server_count=1,
                  worker_extension_cls='dcatpfi_tools.service_dedicated_worker.DedicatedWorker')
        with patch.object(service, 'declared_middlewares'), patch.object(service, 'verified_stack', return_value=True):
            for args.port in (1, 28081, 45132, 65535):
                self.assertTrue(service.validate(args))
            for args.port in (True, -1, 0, 65536, '28081'):
                with self.assertRaisesRegex(ValueError, 'SERVICE_PORT'):
                    service.validate(args)


class Vision(unittest.TestCase):
    def run_wave(self, patches, pairs, *, spans=((0, 4),), swaps=((2, 3),)):
        from tools.service_validation.paired_images import image_reads
        name = 'b3.row20.image_previous'
        role = catalogue.CONTRACTS[name].role
        owners = NS(members=(0, 1, 2, 3), tp=((0, 1), (2, 3)))
        read = dict(images=len(spans), patches=spans[-1][1], pairs=len(swaps),
                    spans=list(map(list, spans)), swaps=list(map(list, swaps)))
        report = dict(membership_sha256='x', batches={}, steps=2, readers=2,
                      role=role.key, reader=role.reader('q4'), missing=0, attempts=dict(consumed=2),
                      visual=dict(images=2, patches=patches, pairs=pairs),
                      examples={'1-single': dict(step=1, read=read)})
        query = dict(ranks=[dict(rank=r, value=dict(report=deepcopy(report))) for r in owners.members])
        return image_reads(lambda _: query, 'a', [range(4)], owners, name)

    def test_residual_single_and_double(self):
        self.assertEqual(self.run_wave(8, 2)['same_image_pairs'], 4)
        self.assertEqual(self.run_wave(5, 1)['same_image_pairs'], 2)

    def test_equal_tp_lies(self):
        for patches, pairs in ((8, 1), (5, 2), (4, 1)):
            with self.assertRaisesRegex(ValueError, 'PAIRED_VISUAL_SAMPLE'):
                self.run_wave(patches, pairs)

    def test_no_cross_image_borrow(self):
        with self.assertRaisesRegex(ValueError, 'PAIRED_VISUAL_SPANS'):
            self.run_wave(8, 2, spans=((0, 4), (4, 8)), swaps=((2, 3), (3, 4)))

    def test_row35(self):
        from tools.service_release.paired_kit import requirement
        title = '注意力输入形状改变 tiling 和并行粒度，影响浮点累加顺序'
        row = dict(row=35, fault='旧标题', calculation=dict(requirement=title))
        self.assertEqual(requirement(row), title)
        self.assertNotIn(35, catalogue.RUNTIME_ROWS)
        with self.assertRaises(ValueError):
            requirement(dict(row, calculation=dict(requirement='旧标题')))


class Expert(unittest.TestCase):
    def test_consumption_after_detail_cap(self):
        import test_ep_stack_call as fx
        from dcatpfi_tools.service_ep_route import route_layers
        from fault_injection.b3 import service_expert_join as join
        from tools.service_validation import ep_route_review as review
        from tools.service_validation.archive_protocol import legacy_profiles
        from tools.service_validation.paired_samples import expert_delta
        self.assertEqual(join.SAMPLE_STEPS, 96)
        # Replay historical CPU ranks only. In production the release owns all roles.
        self.enterContext(legacy_profiles())
        task = fx.Stack()
        self.addCleanup(task.doCleanups)
        task.setUp()
        task.configure(fx.binding.ROUTE_NAMES, fx.route_call.RouteLayers)
        own = task.owners
        with patch.object(join, 'SAMPLE_STEPS', 1):
            for name in fx.binding.ROUTE_NAMES:
                ctl, _, first = task.cycle(name, declared=True, route_steps=1)
                ctl, raw, last = task.cycle(name, declared=True, route_steps=2)
                a, b = ([x['report'] for x in rows] for rows in (first, last))
                paths = ctl.layer_paths
                epoch = b[0]['epoch']
                spec = catalogue.CONTRACTS[name]

                def joined(rows):
                    return route_layers([dict(r['report'], pending_join=True) for r in rows],
                        ctl.layout, own.members, k=ctl.topk, epoch=epoch, mode=spec.mode,
                        owners=own, name=name, paths=paths)

                self.assertEqual(joined(raw), b)
                for item in b[2:]:
                    for st in item['stream']:
                        self.assertEqual(st['local_tokens'], 0)
                        self.assertEqual(st['remote_to_idle'], st['from_peer'])
                        self.assertEqual(st['from_peer'], st['active_pairs'])
                for field in ('remote_to_idle', 'active_pairs', 'from_peer', 'route_changes'):
                    bad = deepcopy(raw)
                    bad[-1]['report']['stream'][0][field] -= 1
                    with self.assertRaises((ValueError, RuntimeError), msg=field):
                        joined(bad)
                queries, waves = {}, []
                for i, rows in enumerate((a, b)):
                    queries[f'run-query-{i}'] = dict(ranks=[dict(value=dict(report=r)) for r in rows])
                    delta = [expert_delta(r, a[j] if i else None) for j, r in enumerate(rows)]
                    hits = [sum(z['hits'] for z in ds) for ds in delta]
                    reads = [sum(2*z['dispatch_steps'] + z['selector_reads'] for z in ds) for ds in delta]
                    waves.append(dict(hits=hits, calls=hits, images=reads))
                result = review._sampled_waves(dict(waves=waves, images=[r['readers'] for r in b]),
                        queries.__getitem__, 'run', dict(name=name, version=spec.version),
                        dict(k=ctl.topk, filter={}), None, b, own, ctl.layout, epoch, paths)
                self.assertEqual((result['completed_steps'], result['replayed_steps']), (2, 1))
                self.assertEqual(result['remote_to_idle'], sum(r['from_peer'] for r in b))
                self.assertTrue(result['continued'] and result['named_site_consumed'])
                self.assertGreater(waves[-1]['domain_changes'], 0)
                self.assertEqual(result['domain_changes'], sum(w['domain_changes'] for w in waves))
                self.assertFalse(result['full_replay'] or result['selection_change_proven']
                                 or result['final_effect_proven'])


class Methods(unittest.TestCase):
    def test_observe_source_is_audit_only(self):
        from fault_injection.b3.service_qsa_input import observe_source
        from fault_injection.b3.bindings.interfaces import edge
        contract = edge('self x', 'self.consumer(x.view(-1, 64))')
        original = b'def forward(self, x):\n    return self.consumer(x.view(-1, 64))\n'
        with TemporaryDirectory() as root:
            file = Path(root) / 'test.py'
            ref = sha256(original).hexdigest()
            for source in (original, b'# unrelated\n' + original, original + b'unrelated = 123\n'):
                file.write_bytes(source)
                evidence = {}
                observe_source(NS(__file__=file), 'example', (ref,), evidence)
                self.assertEqual(evidence['measured']['example'], sha256(source).hexdigest())
                self.assertEqual(evidence.get('unverified', []), [] if source == original else ['example'])
                contract.review(ast.parse(source).body[0])
        for wrong in (original.replace(b'self, x', b'self, y'),
                      original.replace(b'64', b'128'), original.replace(b'consumer', b'other'),
                      original.replace(b'return', b'return 1\n    return'),
                      original.replace(b'return', b'if False: return')):
            with self.assertRaisesRegex(ValueError, 'METHOD_'):
                contract.review(ast.parse(wrong).body[0])

    def test_intermediate_tensor_layout(self):
        from fault_injection.b3.bindings.interfaces import edge
        proof = edge('self key value', 'self.submit(*data)', layout=('data = (key, value)',))
        source = 'def run(self, key, value):\n    data = (key, value)\n    self.submit(*data)\n'
        proof.review(ast.parse(source).body[0])
        for data in ('(value, key)', '(key, value)\\n    data = (value, key)', '(key.T, value)'):
            changed = source.replace('(key, value)', data.replace('\\n', '\n'))
            with self.assertRaisesRegex(ValueError, 'METHOD_LAYOUT'):
                proof.review(ast.parse(changed).body[0])

    def test_method_and_first_call_identity(self):
        from fault_injection.b3.bindings.interfaces import review, pin, edge
        from fault_injection.b3.quant_squeeze_v2 import SqueezeV2

        class Layer:
            def forward(self, x):
                return self.reader(x)

            def reader(self, x):
                return x

            def bad(self, y):
                return self.reader(y)

        layer = Layer()
        contract = edge('self x', 'self.reader(x)')
        review(layer.forward, contract)
        with self.assertRaisesRegex(ValueError, 'METHOD_SIGNATURE'):
            review(layer.bad, contract)
        lookup = pin(layer, 'forward')
        self.assertEqual(lookup()(3), 3)
        state = NS(pins=[])
        SqueezeV2._bind(state, layer, 'forward', lambda original, x: original(x) + 1)
        saved = layer.forward
        self.assertEqual(saved(4), 5)
        with self.assertRaisesRegex(ValueError, 'BRANCH_CALLABLE_DRIFT'):
            lookup()
        with patch.object(Layer, 'forward', Layer.bad):
            with self.assertRaisesRegex(ValueError, 'BRANCH_CALLABLE_DRIFT'):
                saved(5)
        layer.forward = layer.bad
        with self.assertRaisesRegex(ValueError, 'BRANCH_CALLABLE_DRIFT'):
            saved(5)

    def test_patch_chain(self):
        import tools
        from fault_injection.b3.bindings.interfaces import edge
        self.enterContext(patch.object(sys, 'path', [*sys.path, *tools.__path__]))
        from p3_static_registry import patch_declarations
        from tools.framework_analysis.patches import PatchIndex
        from tools.framework_analysis.sources import SourceTree
        root = Path(self.enterContext(TemporaryDirectory()))
        upstream = 'class Core:\n    def forward(self, x):\n        return self.reader(x)\n'
        one = 'from vllm.base import Core as Base\nfrom vllm_ascend.one import One\nTarget = Base\nTarget.forward = One.forward\n'
        two = 'from vllm_ascend.one import One\nfrom vllm_ascend.two import Two\nsetattr(One, "forward", Two.forward)\n'
        def index(a=one, b=two, implementation=upstream):
            modules = {'vllm.base': upstream,
                       'vllm_ascend.one': upstream.replace('Core', 'One'),
                       'vllm_ascend.two': implementation.replace('Core', 'Two'),
                       'vllm_ascend.patch.worker.patch_first': a,
                       'vllm_ascend.patch.worker.patch_next': b}
            manifest, packets = {}, []
            for module, source in modules.items():
                path = module.replace('.', '/') + '.py'
                (root / path).parent.mkdir(exist_ok=True, parents=True)
                (root / path).write_bytes(source.encode())
                digest = manifest[path] = sha256(source.encode()).hexdigest()
                if '.patch.' in module:
                    packets.append(dict(path=path, sha256=digest,
                                        declarations=patch_declarations(source, module)))
            return PatchIndex(SourceTree(root, manifest), packets)
        target = 'vllm.base.Core.forward'
        chain = ('vllm_ascend.one.One.forward', 'vllm_ascend.two.Two.forward')
        contract = edge('self x', 'self.reader(x)')
        result = index().review_chain(target, chain, contract)
        self.assertEqual(len(result['steps']), 2)
        self.assertFalse(result['activation_proven'])
        for bad in (index(one.replace('Target.forward', 'Target.other')),
                    index(b=two.replace('Two.forward', 'One.forward')),
                    index(a=one + 'Base.forward = One.forward\n')):
            with self.assertRaisesRegex(ValueError, 'PATCH_'):
                bad.review_chain(target, chain, contract)
        with self.assertRaisesRegex(ValueError, 'METHOD_CONSUMER'):
            index(implementation=upstream.replace('reader', 'other')).review_chain(target, chain, contract)

    def test_dynamic_branch_accounting(self):
        from fault_injection.b3.bindings.branches import QSA_BRANCHES as paths
        from fault_injection.b3.service_composite import BranchSpec, CompositePlan
        def method():
            pass
        li = NS(pack_qsa_group_indices_npu=method)
        gbsa = NS(generic_block_sparse_attention=method)
        points = [NS(impl=NS(do_kv_cache_update=method), li=li, gbsa=gbsa) for _ in range(3)]
        slots = tuple((id(o), n) for o, n, _ in paths.sites(points))
        self.assertEqual(len(slots), 5)
        spec = BranchSpec(paths.role.key, NS(role=paths.role), slots, ('reader',), paths)
        identity = dict(rank=0, boot='b', replica=dict(run='r'))
        plan = CompositePlan.resolve('op', identity, [spec], NS(method='temporary'))
        self.assertIs(plan.branches[0].executions, paths)
        missing = tuple(x for x in slots if x[1] != 'pack_qsa_group_indices_npu')
        with self.assertRaisesRegex(ValueError, 'COMPOSITE_BRANCH_SET'):
            CompositePlan.resolve('op', identity, [replace(spec, writers=missing)], NS(method='temporary'))
        from collections import Counter
        counts = Counter(paths.select(k).key for k in ('independent', 'lightning_v2', 'independent'))
        self.assertEqual(paths.receipt(counts)['consumed'], {'independent': 2, 'lightning_v2': 1})
        with self.assertRaisesRegex(ValueError, 'FUSED_SOURCE_UNEXPOSED'):
            paths.select(None)
        with self.assertRaisesRegex(ValueError, 'BRANCH_UNREVIEWED'):
            paths.select('opaque')
        for bad in ((paths.paths[0],) * 2, (replace(paths.paths[0], boundary='native'),)):
            with self.assertRaisesRegex(ValueError, 'BRANCH_SET_PATH'):
                replace(paths, paths=bad)


class LocalGuard(unittest.TestCase):
    def test_passive_and_live(self):
        from tools.device.window_guard import WindowGuard, Mapping, WindowStopped
        for opened, compute in ((1, False), (0, True)):
            events = []
            rows = [Mapping('other', 238, 2), Mapping('mine', 238, 5, open_count=4),
                    Mapping('else', 238, 3, compute=True)]
            guard = WindowGuard('mine', [(238, 2), (238, 5)], scan=lambda: list(rows),
                issue=lambda: events.append('enable') or 'one',
                clean=lambda gen: events.append(('clean', gen)) is None,
                leave=lambda: events.append('exit') is None)
            guard.inject()
            self.assertTrue(guard.poll())
            rows.append(Mapping('other', 238, 5, open_count=opened, compute=compute))
            self.assertFalse(guard.poll())
            rows.clear()
            with self.assertRaisesRegex(WindowStopped, 'MAPPING_CONFLICT'):
                guard.inject()
            guard.close()
            self.assertEqual(events, ['enable', ('clean', 'one'), 'exit'])

    def test_unknown_cannot_issue(self):
        from tools.device.window_guard import WindowGuard, Mapping, WindowStopped
        guard = WindowGuard('mine', [(238, 2)], scan=lambda: [Mapping('other', 238, 2, open_count=-1)],
                            issue=self.fail, clean=self.fail, leave=lambda: True)
        with self.assertRaisesRegex(WindowStopped, 'MAPPING_UNKNOWN'):
            guard.inject()
        self.assertTrue(guard.closed.is_set())
