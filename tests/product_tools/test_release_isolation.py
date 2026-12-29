"""Exercise the shipped review tools in a flat scratch directory and as normal packages."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools.service_release import build_paired_accept, gate, image_check, paired_provenance
from tools.service_release.inventory import sha
from tools.service_validation import build_dedicated, build_discovery


class Isolation(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_flat_discovery_bundle(self):
        self.assertIs(build_dedicated.window_sources, build_discovery.window_sources)
        files = build_discovery.window_sources()
        self.assertEqual({f.parent for f in files}, {Path(build_discovery.__file__).parent})
        wheel = self.root / 'fixture.whl'
        with ZipFile(wheel, 'w') as z:
            z.writestr('dcatpfi_tools/service_discovery.py', '')
        build = dict(wheel=wheel.name, sha256=sha(wheel.read_bytes()),
                     clean_builds=2, qualification_granted=False)
        (self.root / 'build.json').write_text(json.dumps(build))
        dest = self.root / 'stage'
        with patch.object(build_discovery, 'fixtures', return_value=[]):
            build_discovery.stage(dest, self.root)
        receipts = json.loads((dest / 'inputs.json').read_bytes())
        for f in files:
            self.assertEqual(sha(f.read_bytes()), receipts[f.name])
            self.assertEqual((dest / f.name).read_bytes(), f.read_bytes())
        # Assemble argv only. Do not require a Docker daemon, GPU, NPU or host checkout.
        self.isolated(dest, """
import service_window20 as host
args = host.cmd(False, host.ROOT / 'check')
assert '--device' not in args and args[args.index('--network') + 1] == 'none'
assert host.HERE == Path.cwd()
""")

    def isolated(self, where, program):
        code = 'from pathlib import Path\nimport sys\nsys.path.insert(0, str(Path.cwd()))\n'
        subprocess.run([sys.executable, '-B', '-I', '-S', '-c', code + program],
                       cwd=where, check=True, timeout=30)

    def test_replay_in_flat_and_package_layouts(self):
        src = Path(build_discovery.__file__).parent
        stage = self.root / 'review'
        stage.mkdir()
        shutil.copytree(src / 'replay', stage / 'replay', ignore=shutil.ignore_patterns('__pycache__'))
        for f in ('service_trial21', 'range_v41', 'range_evidence', 'range_off', 'sampling',
                  'reduction', 'replay_evidence', 'nonfinite', 'destination_evidence',
                  'tp8_preflight21', 'v41_roles45', 'vocabulary_trial75'):
            shutil.copyfile(src / (f + '.py'), stage / (f + '.py'))
        check = """
for provider in (trial.range_checks, trial.reduction_checks, trial.sampling_checks,
                 trial.mass_checks, trial.output_checks, trial.destination_checks):
    assert Path(provider().__file__).parent == Path(trial.__file__).parent
assert trial.range_checks(True).NAME == trial.RANGE_NAME
assert callable(preflight.parsed_config) and callable(roles.installed)
# A pressure review lazily imports the original OFF contrast reader.
from unittest.mock import patch
from importlib import import_module
package = trial.__package__
prefix = package + '.' if package else ''
decisions = import_module(prefix + 'replay.decisions')
comparison = import_module(prefix + 'replay.comparison')
window = {'validated': [{'off_token_difference': True}]}
joined = {'formal': 'qx35', 'measured': 'qxe35', 'artifact': trial.RANGE_WHEEL}
controls = {}
with patch.object(Path, 'exists', return_value=True), patch.object(comparison, 'compare_windows', side_effect=StopIteration):
    try:
        decisions.range_recovery(controls, window, window, joined, True, [])
    except StopIteration:
        pass
    else:
        raise AssertionError('recovery did not reach the contrast reader')
assert controls == {'verified': False, 'post_clean': 'pending_review'}
assert Path(sys.modules[prefix + 'range_off'].__file__).parent == Path(trial.__file__).parent
"""
        self.isolated(stage, 'import service_trial21 as trial, tp8_preflight21 as preflight, v41_roles45 as roles\n' + check)
        self.isolated(self.root, 'from review import service_trial21 as trial, tp8_preflight21 as preflight, v41_roles45 as roles\n' + check)

    def test_posix_loader_needs_only_its_siblings_and_rejects_shadow(self):
        entry = self.root / 'image_check.py'
        shutil.copyfile(image_check.__file__, entry)
        (self.root / 'probe.py').write_text(
            'import unittest, sys\nclass Probe(unittest.TestCase):\n'
            '    def test_path(self):\n        self.assertFalse(any(p.endswith("_lab") for p in sys.path))\n')
        (self.root / 'reference.json').write_text(json.dumps(dict(posix=['probe.Probe.test_path'])))
        cmd = [sys.executable, '-B', '-I', '-S', str(entry), '--posix']
        self.assertIn(b'POSIX_PASS', subprocess.check_output(cmd, cwd=self.root, stderr=subprocess.STDOUT))
        (self.root / 'dcatpfi_tools').mkdir()
        rejected = subprocess.run(cmd, cwd=self.root, capture_output=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn(b'IMAGE_CHECK_SHADOW', rejected.stderr)

    def test_runner_restore_requires_exactly_one_reviewed_consumer(self):
        from fault_injection.b3.bindings import registry
        for profile in ('q4', 'v41'):
            reader = image_check.installed_readers(profile)['pcp.restore_padding']
            self.assertEqual(reader['expected_reader'], 'pcp.restore_hidden_states')
        entries = tuple(registry.REGISTRY)
        edge, = [e for e in entries if e.scope == 'runner' and 'pcp_restore' in e.names]
        for invalid in (tuple(e for e in entries if e != edge), entries + (edge,)):
            with patch.object(registry, 'REGISTRY', invalid):
                with self.assertRaisesRegex(ValueError, 'IMAGE_CHECK_PCP_READER'):
                    image_check.installed_readers('q4')

    def test_denied_namespaces_and_pinned_replay(self):
        for name in ('untrusted_lab', 'tools', 'experiments', 'tests'):
            self.assertTrue(gate.development(name))
            (self.root / 'paired_accept.py').write_text(f'import {name}.helper\n')
            with self.assertRaisesRegex(ValueError, 'VALIDATION_DEVELOPMENT_IMPORT'):
                build_paired_accept.modules(self.root)
        self.assertFalse(gate.development('dcatpfi_tools'))
        current = sha(Path(build_paired_accept.__file__).read_bytes())
        key = 'tools/service_release/build_paired_accept.py'
        old, reviewed = next(iter(paired_provenance.REPLAY_BUILDERS))
        self.assertEqual(reviewed, current)
        receipt = dict(client=dict(product_included=False, qualification_granted=False), tools={key: old})
        # Even an approved builder pair cannot bypass source verification.
        with patch.object(paired_provenance, '_file', return_value=b'changed'):
            with self.assertRaisesRegex(ValueError, 'REVIEW_TOOL'):
                paired_provenance.reproduce(self.root, 'old', receipt)
            receipt['tools'][key] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'CLIENT_BUILDER'):
                paired_provenance.reproduce(self.root, 'old', receipt)
