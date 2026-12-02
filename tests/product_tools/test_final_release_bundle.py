"""Synthetic evidence only: final bundle must invoke the real L3 chain gate."""
import copy
import json
import unittest

import test_contract as fixture
from acceptance_bundle import archive
from final_release_bundle import build
from dcatpfi_tools.records import load, sha_file, verify_evidence, Refusal
from dcatpfi_tools.equivalence import ENVIRONMENT_FIELDS


class FinalBundle(unittest.TestCase):
    setUp = fixture.Registration.setUp

    def save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf8')
        return dict(path=path.name, sha256=sha_file(path))

    def prepare(self, defect=None):
        accept = self.root / 'accept'
        accept.mkdir()
        old = copy.deepcopy(self.record)
        # Align this synthetic fixture's declared target with its actual hits.
        census = load(self.root / old['census']['path'])
        old['resolved_targets'] = ['actual.module']
        census['mechanisms'][0]['resolved_targets'] = old['resolved_targets']
        old['census'] = self.save(self.root / 'census.json', census)

        def portable(value):
            if isinstance(value, list):
                return [portable(v) for v in value]
            if isinstance(value, dict):
                if 'path' in value and 'sha256' in value:
                    source = self.root / value['path']
                    self.assertEqual(sha_file(source), value['sha256'])
                    converted = portable(load(source))
                    tmp = self.root / ('converted-' + source.name)
                    self.save(tmp, converted)
                    return archive(tmp, accept)
                return {k: portable(v) for k, v in value.items()}
            return value

        old = portable(old)
        self.save(accept / 'acceptance-record.json', old)
        verify_evidence(old, accept, _acceptance_only=True)
        bundle = load(accept / old['consistency']['path'])
        scalar = load(accept / bundle['cycles'][0]['path'])
        raw = load(accept / bundle['product_effect_raw']['path'])
        scalar['implementation_sha256'] = 'f' * 64
        scalar['cross_process_only'] = True
        if defect != 'same_process':
            for worker in scalar['worker_identity']:
                worker['pid'] += 1000
                worker['process_start_identity'] = f"proc:fixture:{worker['pid']}:20"
                worker['worker_start_identity'] += '-new'
        if defect == 'fingerprint':
            scalar['workers'][0]['phases'][0]['logits'][0]['statistics']['fault_sha256'] = '0' * 64
        if defect == 'targets':
            scalar['workers'][0]['phases'][0]['hit_observations'][0]['hits'][0]['site'] = 'other.module'
        collected = self.root / 'collected'
        scalar_ref = self.save(collected / 'scalar.json', scalar)
        scope = copy.deepcopy(raw['scopes'][0])
        scope.update(effect_raw=scalar_ref, worker_identity=scalar['worker_identity'])
        product_ref = self.save(collected / 'effect.json', dict(scopes=[scope]))
        self.save(collected / 'sources.json', dict(files={r['path']: dict(local=r['path'], sha256=r['sha256'])
            for r in (scalar_ref, product_ref)}))
        if defect == 'sha':
            (collected / 'scalar.json').write_text('{}')
        env = {k: 'test-only' for k in ENVIRONMENT_FIELDS}
        env.update(tp=2, eager=True, model_config_sha256='c' * 64, quant_model_description_sha256='d' * 64,
                   safetensors_index_sha256={'index.json': 'e' * 64}, range={'max_tokens': 4},
                   deployment_parameters={'max_model_len': 1024},
                   implementation_sha256=old['implementation_sha256'], deployment_sha256=old['deployment_sha256'])
        after = dict(env, implementation_sha256='f' * 64)
        if defect == 'environment':
            after['driver'] = 'different'
        semantics = dict(mechanism=old['mechanism'], status='UNCHANGED',
            before_implementation_sha256=old['implementation_sha256'], after_implementation_sha256='f' * 64,
            before_semantics_sha256='9' * 64, after_semantics_sha256='9' * 64)
        values = {'before_environment': env, 'final_environment': after, 'semantic_review': semantics,
                  'source_comparison': dict(semantics, test_fixture_only=True)}
        args = dict(acceptance=accept, final_directory=collected, final_effect='effect.json', output=self.root / 'output')
        for key, value in values.items():
            path = self.root / (key + '.json')
            self.save(path, value)
            args[key] = path
        return args

    def test_valid_chain_keeps_acceptance_originals_unchanged(self):
        args = self.prepare()
        hashes = {p: sha_file(p) for p in args['acceptance'].rglob('*') if p.is_file()}
        result = build(**args)
        self.assertEqual(result['status'], 'FINAL_RELEASE_CHAIN_VERIFIED')
        self.assertFalse(result['qualification_granted'])
        self.assertTrue(result['l3_registration_still_required'])
        for path, sha in hashes.items():
            self.assertEqual(sha_file(path), sha)
        with self.assertRaisesRegex(ValueError, 'NEW_FINAL_BUNDLE'):
            build(**args)

    def test_same_process_refuses(self):
        with self.assertRaisesRegex(Refusal, 'FRESH_PROCESS'):
            build(**self.prepare('same_process'))

    def test_changed_fingerprint_refuses(self):
        with self.assertRaisesRegex(Refusal, 'FINGERPRINT_MISMATCH'):
            build(**self.prepare('fingerprint'))

    def test_changed_targets_refuse(self):
        with self.assertRaisesRegex(ValueError, 'ACTUAL_RF_TARGETS_CHANGED'):
            build(**self.prepare('targets'))

    def test_corrupt_original_refuses(self):
        with self.assertRaises(ValueError):
            build(**self.prepare('sha'))

    def test_environment_drift_refuses(self):
        with self.assertRaisesRegex(ValueError, 'ENVIRONMENT_CHANGED'):
            build(**self.prepare('environment'))
