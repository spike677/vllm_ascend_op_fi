import copy,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import subprocess
import torch
from fault_injection.b3.runtime import Runtime
from fault_injection.b3.group import Group
from fault_injection.b3.survey import inspect_worker,combine,unchanged_signature
from fault_injection.b3.stack_probe import probe_native
from test_runtime_candidate import Runner


class SurveyTests(unittest.TestCase):
    def test_readonly_catalogue_matches_normal_without_installing_any_hook(self):
        worker=types.SimpleNamespace(rank=0,model_runner=Runner())
        group=Group((0,1),0)
        exchange=lambda row:[dict(row,rank=r) for r in group.members]
        before=unchanged_signature(worker.model_runner.model,worker.model_runner)
        with patch.object(Runtime,'_install_dispatchers',side_effect=AssertionError('installed')):
            report=inspect_worker(worker,group=group,exchange=exchange)
        self.assertEqual(unchanged_signature(worker.model_runner.model,worker.model_runner),before)
        self.assertFalse(report['fault_binding_installed']);self.assertFalse(report['permit_installed'])
        other=types.SimpleNamespace(rank=0,model_runner=Runner())
        product=Runtime(other,group=group,exchange=exchange)
        for name,value in product.catalogue.items():
            census=copy.deepcopy(report['recipes'][name]['catalogue'])
            actual=copy.deepcopy(value)
            # A new Worker gets a different cache key. Every semantic field,
            # target and source observation must still match the read-only run.
            if 'cache_key' in census['environment']:
                self.assertNotEqual(census['environment'].pop('cache_key'),actual['environment'].pop('cache_key'))
            else:
                self.assertEqual(census['environment']['state'],'unavailable')
                self.assertFalse(actual['supported'])
            self.assertEqual(census,actual,name)
        self.assertTrue(report['readonly_verified']);self.assertFalse(report['qualified'])
        self.assertEqual(report['c22_target_comparison']['status'],'MATCHED')
        self.assertEqual(report['c22_target_comparison']['internal_recipes'],67)

    def test_readonly_runtime_cannot_be_used_to_enable(self):
        r=Runtime(types.SimpleNamespace(rank=0,model_runner=Runner()),group=Group((0,1),0),exchange=lambda row:[row],readonly=True)
        with self.assertRaisesRegex(ValueError,'READONLY_SURVEY_CANNOT_ENABLE'):r.enable('b3.row18.norm_output','owner',1)
        self.assertIsNone(r.owner);self.assertEqual(r.dispatch_hooks,[])

    def test_same_count_with_a_redirected_live_target_fails_c22_comparison(self):
        from fault_injection.b3.survey_compare import compare_runtime
        r=Runtime(types.SimpleNamespace(rank=0,model_runner=Runner()),group=Group((0,1),0),exchange=lambda row:[row],readonly=True)
        name=next(n for n,pairs in r.target_cache.items() if pairs)
        pairs=r.target_cache[name];site,module=pairs[0]
        r.target_cache[name]=[('wrong.'+site,module),*pairs[1:]]
        report=compare_runtime(r)
        self.assertEqual(report['status'],'MISMATCH');self.assertFalse(report['recipes'][name]['matched'])

    def test_missing_duplicate_or_wrong_rank_stays_unknown(self):
        rows=[dict(rank=i,members=[0,1],readonly_verified=True) for i in (0,1)]
        self.assertEqual(combine(rows,[0,1])['status'],'READONLY_COMPLETE')
        for bad in (rows[:1],[rows[0],rows[0]],[rows[0],dict(rows[1],members=[0,2])]):
            self.assertEqual(combine(bad,[0,1])['status'],'UNKNOWN')
            self.assertFalse(combine(bad,[0,1])['qualified'])

    def test_bad_native_sha_does_not_spawn_or_load(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'wrong.so';p.write_bytes(b'invalid')
            with patch('subprocess.run',side_effect=AssertionError('loaded')):
                result=probe_native(p,'f'*64,['b3_hccl_state'])
            self.assertEqual(result['status'],'REJECTED_BEFORE_LOAD')

    def test_native_timeout_and_signal_isolated_from_parent(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'lib.so';p.write_bytes(b'fixture');sha=hashlib.sha256(p.read_bytes()).hexdigest()
            with patch('subprocess.run',side_effect=subprocess.TimeoutExpired('child',1)):
                result=probe_native(p,sha,['entry'])
                self.assertEqual(result['reason'],'NATIVE_PROBE_TIMEOUT')
            with patch('subprocess.run',return_value=types.SimpleNamespace(returncode=-11,stderr='signal',stdout='')):
                result=probe_native(p,sha,['entry'])
                self.assertEqual(result['status'],'NEEDS_ADAPTATION');self.assertFalse(result['functions_called'])


if __name__=='__main__':unittest.main()
