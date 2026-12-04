"""Synthetic evidence only: final bundle must invoke the real L3 chain gate."""
import copy
import json
import unittest

import test_contract as fixture
from acceptance_bundle import archive
from final_release_bundle import build, representative
from dcatpfi_tools.records import load, sha_file, verify_evidence, Refusal
from dcatpfi_tools.equivalence import ENVIRONMENT_FIELDS


class FinalBundle(unittest.TestCase):
    setUp = fixture.Registration.setUp

    def save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf8')
        return dict(path=path.name, sha256=sha_file(path))

    def prepare(self, defect=None, same_release=False):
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
        target=old['implementation_sha256'] if same_release else 'f'*64
        scalar['implementation_sha256'] = target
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
        after = dict(env, implementation_sha256=target)
        if defect == 'environment':
            after['driver'] = 'different'
        semantics = dict(mechanism=old['mechanism'], status='UNCHANGED',
            before_implementation_sha256=old['implementation_sha256'], after_implementation_sha256=target,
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

    def test_measured_final_cycle_keeps_old_automatic_acceptance(self):
        from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import MEASURED
        args=self.prepare();collected=args['final_directory']
        old_hashes={p:sha_file(p) for p in args['acceptance'].rglob('*') if p.is_file()}
        scalar=load(collected/'scalar.json');scalar['recovery_protocol']=MEASURED
        for worker in scalar['workers']:
            for phase in worker['phases']:
                for row in phase['logits']:row['request_id']=phase['phase']+'-'+str(row['logical_request'])
        scalar_ref=self.save(collected/'scalar.json',scalar)
        raw=load(collected/'effect.json');scope=raw['scopes'][0]
        scope.update(recovery_protocol=MEASURED,effect_raw=scalar_ref)
        for rank in scope['evidence']['ranks']:rank['canary_exact']=None
        product_ref=self.save(collected/'effect.json',raw)
        self.save(collected/'sources.json',dict(files={r['path']:dict(local=r['path'],sha256=r['sha256']) for r in (scalar_ref,product_ref)}))
        result=build(**args)
        self.assertEqual(result['status'],'FINAL_RELEASE_CHAIN_VERIFIED')
        self.assertEqual(load(args['output']/'final-record.json')['recovery_protocol'],MEASURED)
        for p,digest in old_hashes.items():self.assertEqual(sha_file(p),digest)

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

    def test_rf_representative_keeps_own_three_cycle_record(self):
        args=self.prepare(same_release=True);build(**args)
        result=representative(acceptance=args['acceptance'],acceptance_environment=args['before_environment'],
            representative_bundle=args['output'],output=self.root/'borrow')
        self.assertEqual(result['status'],'FINAL_RELEASE_REPRESENTATIVE_CHAIN_VERIFIED')
        self.assertFalse(result['qualification_granted'])
        own=load(args['acceptance']/'acceptance-record.json');final=load(self.root/'borrow/final-record.json')
        self.assertEqual(own['census'],final['census']);self.assertEqual(own['consistency'],final['consistency'])

    def test_prior_release_cannot_use_representative_builder(self):
        args=self.prepare();build(**args)
        with self.assertRaisesRegex(ValueError,'PRIOR_RELEASE'):
            representative(acceptance=args['acceptance'],acceptance_environment=args['before_environment'],
                representative_bundle=args['output'],output=self.root/'borrow')

    def test_representative_builder_refuses_environment_drift(self):
        args=self.prepare(same_release=True);build(**args)
        env=load(args['before_environment']);env['driver']='changed';self.save(args['before_environment'],env)
        with self.assertRaisesRegex(ValueError,'SAME_ENVIRONMENT'):
            representative(acceptance=args['acceptance'],acceptance_environment=args['before_environment'],
                representative_bundle=args['output'],output=self.root/'borrow')

    def test_other_rf_mechanism_retains_its_own_targets(self):
        # Synthetic second fixture only; production originals are never edited.
        args=self.prepare(same_release=True);build(**args)
        second=self.root/'second';second.mkdir();counter=[0]
        def convert(value):
            if isinstance(value,list):return [convert(v) for v in value]
            if isinstance(value,dict):
                if 'path' in value and 'sha256' in value:
                    original=args['acceptance']/value['path']
                    self.assertEqual(sha_file(original),value['sha256'])
                    data=convert(load(original));counter[0]+=1
                    path=self.root/('second-fixture-'+str(counter[0])+'.json')
                    self.save(path,data);return archive(path,second)
                return {k:convert(v) for k,v in value.items()}
            if value=='18.api_half':return '18.variance_under4'
            if value=='actual.module':return 'own.actual.module'
            return value
        own=convert(load(args['acceptance']/'acceptance-record.json'))
        self.save(second/'acceptance-record.json',own)
        result=representative(acceptance=second,acceptance_environment=args['before_environment'],
            representative_bundle=args['output'],output=self.root/'borrow')
        self.assertEqual(result['mechanism'],'18.variance_under4')
        self.assertEqual(result['representative'],'18.api_half')
        final=load(self.root/'borrow/final-record.json')
        self.assertEqual(final['resolved_targets'],['own.actual.module'])
        verify_evidence(final,self.root/'borrow')
