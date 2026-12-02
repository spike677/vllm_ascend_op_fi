"""Scheduler boundaries must survive additions to the integrated regression."""
import unittest
from launcher import CASES, NATIVE_SHA


class PublicJobs(unittest.TestCase):
    def test_host_run_selection_has_no_product_or_torch_import(self):
        import os,subprocess,sys
        from pathlib import Path
        root=Path(__file__).resolve().parents[2]/'experiments/q38_a2_full_20261201'
        code="import sys;sys.path.insert(0,sys.argv[1]);from launcher import run_command;run_command('cross_text',['18.api_half']);assert not any(x=='demoncat' or x=='torch' for x in sys.modules)"
        result=subprocess.run([sys.executable,'-I','-S','-c',code,str(root)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_rope_short_negative_requires_actual_ineligible_sites_and_both_ranks(self):
        import copy
        from row6_product import validate_short_negative
        site=dict(eligible=False,reason='POSITIONS_WITHIN_4096_UNCHANGED',changed=0,
                  changed_elements=0,consumed=False,restored=False)
        counts=dict(observed=1,eligible=0,attempted=0,applied=0,changed=0,consumed=0,restored=0,failed=0)
        good=dict(normal=dict(choices=[1]),fault=dict(choices=[1]),
            status=dict(requests=[dict(ranks=[dict(rank=i,status='OBSERVED',reasons=[],coverage=counts,sites=[site]) for i in (0,1)])]),
            disable=dict(recovery=dict(bytes_restored=True,resources_zero=True,canary_exact=True,restored=True)))
        self.assertTrue(validate_short_negative(good))
        mutations=[lambda d:d['fault'].update(choices=[2]),lambda d:d['status']['requests'][0]['ranks'].pop(),
            lambda d:d['status']['requests'][0]['ranks'][0]['coverage'].update(applied=1),
            lambda d:d['status']['requests'][0]['ranks'][0]['sites'].clear(),
            lambda d:d['status']['requests'][0]['ranks'][0]['sites'][0].update(reason='UNKNOWN'),
            lambda d:d['disable']['recovery'].update(resources_zero=False)]
        for mutate in mutations:
            bad=copy.deepcopy(good);mutate(bad)
            with self.assertRaises(ValueError):validate_short_negative(bad)

    def test_prior_deployments_reuse_real_harnesses(self):
        self.assertTrue(CASES['public_query28'][-1].endswith('/row28_product.py'))
        self.assertTrue(CASES['public_rope6'][-1].endswith('/row6_product.py'))
        self.assertEqual(CASES['kv14'],CASES['kv40'])
        self.assertTrue(CASES['collective38_native'][-1].endswith('/row38_native_product.py'))
        self.assertNotEqual(CASES['collective38_native'],CASES['smoke38'])

    def test_same_worker_groups_and_distinct_variance(self):
        core = CASES['public_core']
        self.assertEqual(core[core.index('--mechanism') + 1:core.index('--effect-probe')],
                         ['18', '22'])
        self.assertEqual(CASES['public_alias'][-3:],['--mechanism','15','--effect-probe'])
        self.assertEqual(CASES['public_matmul'][-3:],['--mechanism','39mr','--effect-probe'])
        self.assertEqual(CASES['public_output'][-3:],['--mechanism','39','--effect-probe'])
        for suffix in ('over4', 'under4'):
            command = CASES['public_' + suffix]
            self.assertEqual(command[command.index('--variance18') + 1], suffix)
            self.assertEqual(command[command.index('--mechanism') + 1], '18')

    def test_batch_and_visual_cannot_share_text_scheduler(self):
        batch = CASES['public_batch']
        self.assertEqual(batch[batch.index('--mechanism') + 1], 'batch')
        self.assertIn('--batch-canary-negative', batch)
        self.assertEqual(CASES['public_vision'][-3:], ['--mechanism', '17','--effect-probe'])

    def test_does_not_reintroduce_denominator_or_paged_variant(self):
        for name, command in CASES.items():
            if not name.startswith('public_'):
                continue
            self.assertNotIn('28', command)
            self.assertNotIn('33', command)

    def test_native_requires_pinned_artifact_and_all_three_mechanisms(self):
        command=CASES['public_native']
        self.assertEqual(command[command.index('--mechanism')+1:command.index('--effect-probe')],
                         ['41','26fia','20'])
        self.assertEqual(command[command.index('--native-sha256')+1],NATIVE_SHA)
        self.assertIn('--full-recovery-trace',command)
        representative=CASES['effect_native']
        self.assertEqual(representative[representative.index('--mechanism')+1],'20')
        self.assertIn('--effect-raw',representative)
        self.assertEqual(representative[representative.index('--native-sha256')+1],NATIVE_SHA)
        remaining=CASES['effect_native_remaining']
        self.assertEqual(remaining[remaining.index('--mechanism')+1:remaining.index('--effect-probe')],['41','26fia'])
        self.assertIn('--effect-raw',remaining)
        self.assertEqual(remaining[remaining.index('--native-sha256')+1],NATIVE_SHA)


class WindowBudgetTests(unittest.TestCase):
    def test_grouped_development_jobs_use_one_actual_service_and_fixed_budget(self):
        from launcher import case_timeout
        for name,count,profile in [('effect_shared_weight_more',3,None),('effect_shared_kv',10,None),
            ('effect_shared_visual',9,'vision_deterministic_64_tokens4'),('effect_shared_communication',2,'text_1024_tokens16')]:
            command=CASES[name]
            self.assertEqual(command[2],'/source/experiments/q38_a2_full_20261201/shared_profile_probe.py')
            self.assertEqual(len(command[command.index('--mechanisms')+1:]),count)
            self.assertLessEqual(case_timeout(name),7200)
            if profile:self.assertEqual(command[command.index('--profile')+1],profile)

    def test_budget_is_set_before_run_and_window_remains_bounded(self):
        from launcher import case_timeout,window_timeout
        self.assertEqual(case_timeout('kv14'),2100)
        self.assertEqual(case_timeout('public_batch'),1500)
        self.assertEqual(window_timeout(['public_under4','public_batch']),3300)
        self.assertEqual(window_timeout(['kv14']),2400)
        for cases in ([],['kv14','kv14'],['kv14','kv40','public_batch'],['unknown']):
            with self.subTest(cases=cases),self.assertRaises(ValueError):window_timeout(cases)


if __name__ == '__main__':
    unittest.main()

class FullProfileTests(unittest.TestCase):
    def test_49_entries_16_classes_and_identical_cross_process_configuration(self):
        from profile_plan import PROFILES,REPRESENTATIVES
        self.assertEqual([len(v) for v in PROFILES.values()],[36,9,2,1,1])
        self.assertEqual(sum(map(len,REPRESENTATIVES.values())),16)
        for profile,names in PROFILES.items():
            self.assertEqual(len(names),len(set(names)))
            self.assertTrue(set(REPRESENTATIVES[profile])<=set(names))
        for label in ('text','vision','communication'):
            full=CASES['full_'+label];cross=CASES['cross_'+label]
            self.assertEqual(cross,full)
        self.assertIn('--native-library',CASES['full_text'])
        self.assertIn('--batch-canary-negative',CASES['full_batch'])
        self.assertIn('--effect-raw',CASES['full_batch'])

    def test_cross_selection_is_observed_identity_not_original_16(self):
        from launcher import run_command
        from profile_plan import PROFILES
        full=run_command('cross_text')
        self.assertNotIn('--run-only',full)
        self.assertEqual(full[full.index('--mechanisms')+1:],PROFILES['text_1024_tokens4'])
        cmd=run_command('cross_text',['18.api_half','3.act_fn_output_mantissa3_round'])
        self.assertEqual(cmd[:cmd.index('--run-only')],CASES['full_text'])
        self.assertEqual(cmd[-2:],['3.act_fn_output_mantissa3_round','18.api_half'])
        with self.assertRaises(ValueError):run_command('cross_text',['17.spatial_padding'])

    def test_same_class_with_different_deployment_cannot_borrow_representative(self):
        from profile_plan import PROFILES,cross_process_groups
        observed=[dict(mechanism=name,profile=profile,implementation_sha256='a'*64,deployment_sha256=('%064x'%i))
            for i,(profile,names) in enumerate(PROFILES.items(),1) for name in names]
        classes={r['mechanism']:'same.class' for r in observed}
        first=cross_process_groups(observed,classes,'a'*64)
        self.assertEqual(len(first),5)
        observed[1]['deployment_sha256']='b'*64
        second=cross_process_groups(observed,classes,'a'*64)
        self.assertEqual(len(second),6)
        self.assertEqual(sum(len(g['mechanisms']) for g in second),49)
        with self.assertRaisesRegex(ValueError,'ALL_FINAL'):cross_process_groups(observed[:-1],classes,'a'*64)
        with self.assertRaisesRegex(ValueError,'IDENTITY'):cross_process_groups(observed,classes,'c'*64)
