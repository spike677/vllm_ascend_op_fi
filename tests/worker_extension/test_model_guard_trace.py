import hashlib
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
from model_guard_trace import ModelGuardTrace, WorkerModelGuardTrace
from model_guard_plan import checks_for_source, installed_checks
import model_guard_control as guard_control


class GuardTraceTest(unittest.TestCase):
    def fixture(self, root, limit=8):
        p = root / 'fixture.py'
        p.write_text('def model(x):\n if x < 0:\n  raise ValueError("negative")\n return x + 1\n', encoding='utf-8')
        ns = {}
        exec(compile(p.read_text(), str(p), 'exec'), ns)
        checks = [dict(path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                       scope='model_step', check_line=i) for i in (2, 3)]
        trace = ModelGuardTrace(root, checks, mechanism='fixture', owner='a', rank=1, step=0, limit=limit)
        return trace, ns['model'], checks

    def test_checks_are_executed_not_inferred_and_failure_propagates(self):
        with tempfile.TemporaryDirectory() as d:
            trace, model, _ = self.fixture(Path(d))
            with trace:
                self.assertEqual(model(2), 3)
                self.assertEqual(model(3), 4)
            self.assertEqual([(c['check_line'], c['executions']) for c in trace.result()['checks']], [(2, 2)])
            trace, model, _ = self.fixture(Path(d))
            with self.assertRaisesRegex(ValueError, 'negative'), trace:
                model(-1)
            self.assertIsNone(sys.gettrace())
            self.assertEqual([c['check_line'] for c in trace.result()['checks']], [2, 3])

    def test_source_binding_control_exclusion_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            trace, model, checks = self.fixture(root, limit=1)
            with self.assertRaises(ValueError), trace:
                model(-1)
            self.assertTrue(trace.result()['truncated'])
            args = dict(mechanism='fixture', owner='a', rank=0, step=1)
            bad = dict(checks[0], scope='control')
            with self.assertRaisesRegex(ValueError, 'CONTROL_PATH'):
                ModelGuardTrace(root, [bad], **args)
            (root / 'fixture.py').write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'SOURCE_CHANGED'):
                ModelGuardTrace(root, checks, **args)

    def test_existing_tracer_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            trace, _, _ = self.fixture(Path(d))
            existing = lambda *args: None
            sys.settrace(existing)
            try:
                with self.assertRaisesRegex(ValueError, 'EXISTING_TRACER'):
                    trace.__enter__()
                self.assertIs(sys.gettrace(), existing)
            finally:
                sys.settrace(None)

    def test_worker_scope_excludes_control_calls_and_retains_model_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);_,model,checks=self.fixture(root)
            def worker(value):return model(value)
            trace=WorkerModelGuardTrace(root,checks,mechanism='fixture',owner='a',rank=0,step=None,
                entry_codes=[worker.__code__],context_reader=lambda frame:{'owner':'a','requests':['request-1']})
            with trace:
                model(3)  # e.g. a control/initialization caller; deliberately excluded.
                self.assertEqual(worker(2),3)
                with self.assertRaisesRegex(ValueError,'negative'):worker(-1)
            result=trace.result()
            self.assertEqual(result['model_steps'],2)
            self.assertEqual([(c['check_line'],c['executions']) for c in result['checks']],[(2,2),(3,1)])
            self.assertEqual(result['checks'][0]['first_context']['requests'],['request-1'])
            self.assertEqual(result['observation_errors'],[])

    def test_observation_failure_never_changes_model_return(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);_,model,checks=self.fixture(root)
            def broken(frame):raise ValueError('missing context')
            trace=WorkerModelGuardTrace(root,checks,mechanism='fixture',owner='a',rank=0,step=None,
                entry_codes=[model.__code__],context_reader=broken)
            with trace:self.assertEqual(model(3),4)
            self.assertTrue(trace.result()['truncated'])
            self.assertTrue(trace.result()['observation_errors'])

    def test_check_plan_distinguishes_evaluation_from_failed_branch(self):
        raw = b'def model(x):\n if x < 0:\n  raise ValueError("bad")\n assert x != 7\n require(x != 8)\n return x\n'
        rows = checks_for_source('fixture.py', raw)
        by_line = {r['check_line']:r for r in rows}
        self.assertEqual(by_line[2]['checks'][0]['kind'], 'condition_evaluated_outcome_unknown')
        self.assertEqual(by_line[3]['checks'][0]['kind'], 'failure_branch')
        self.assertEqual(by_line[4]['checks'][0]['kind'], 'assert_evaluated_outcome_unknown')
        self.assertEqual(by_line[5]['checks'][0]['kind'], 'contract_call_evaluated_outcome_unknown')
        self.assertTrue(all(r['callable']=='model' for r in rows))

    def test_installed_plan_requires_exact_product_source(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'demoncat'/'test.py';p.parent.mkdir()
            p.write_bytes(b'def model(x):\n assert x\n')
            member='src/demoncat/test.py'
            manifest={member:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}}
            rows=installed_checks(root,[member],manifest)
            self.assertEqual(rows[0]['path'],'demoncat/test.py')
            native=root/'demoncat_fault39'/'test.py';native.parent.mkdir();native.write_bytes(p.read_bytes())
            other='fault39/src/demoncat_fault39/test.py';manifest[other]=dict(manifest[member])
            self.assertEqual(installed_checks(root,[other],manifest)[0]['path'],'demoncat_fault39/test.py')
            p.write_bytes(b'def model(x):\n assert not x\n')
            with self.assertRaisesRegex(ValueError,'SOURCE_MISMATCH'):
                installed_checks(root,[member],manifest)
            with self.assertRaisesRegex(ValueError,'NON_PRODUCT'):
                installed_checks(root,['experiments/test.py'],{})

    def test_all_49_dependency_paths_translate_to_installed_sources(self):
        repo=Path(__file__).resolve().parents[2]
        scope=json.loads((repo/'experiments/q38_a2_full_20261201/execution-scope-migrated-20261202.json').read_bytes())
        members=sorted({p for row in scope['rows'] for p in row['dependencies']})
        self.assertEqual(len(scope['rows']),49)
        manifest={}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for member in members:
                raw=(repo/member).read_bytes()
                manifest[member]={'sha256':hashlib.sha256(raw).hexdigest()}
                installed=member.removeprefix('src/').removeprefix('fault39/src/')
                path=root/installed;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
            checks=installed_checks(root,members,manifest)
            self.assertTrue(checks)
            self.assertTrue(any(c['path'].startswith('demoncat_fault39/') for c in checks))
            self.assertTrue(all((root/c['path']).is_file() for c in checks))

    def test_replaced_tracer_is_not_silently_removed(self):
        with tempfile.TemporaryDirectory() as d:
            trace,_,_=self.fixture(Path(d))
            trace.__enter__()
            replacement=lambda *args:None
            sys.settrace(replacement)
            try:
                with self.assertRaisesRegex(RuntimeError,'REPLACED_BY_OTHER'):
                    trace.__exit__(None,None,None)
                self.assertIs(sys.gettrace(),replacement)
            finally:sys.settrace(None)

    def test_model_entries_are_explicit_and_context_does_not_read_tensors(self):
        class Runner:
            def execute_model(self, scheduler_output):
                return guard_control.context(worker,sys._getframe())
            def sample_tokens(self):return 1
        worker=NS(model_runner=Runner(),_demoncat_worker_fault_runtime=NS(_leases={
            'a':NS(owner='owner-a',generation=3,mechanism='row2',phase='ACTIVE')}))
        entries=guard_control.model_entries(worker)
        self.assertEqual(entries,[Runner.execute_model.__code__,Runner.sample_tokens.__code__])
        actual=worker.model_runner.execute_model(NS(num_scheduled_tokens={'request-b':1,'request-a':4}))
        self.assertEqual(actual['request_ids'],['request-a','request-b'])
        self.assertEqual(actual['leases'][0]['owner'],'owner-a')

    def test_owner_generations_are_not_merged_with_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);_,model,checks=self.fixture(root)
            current={'leases':[]}
            trace=WorkerModelGuardTrace(root,checks,mechanism='fixture',owner=None,rank=0,step=None,
                entry_codes=[model.__code__],context_reader=lambda frame:current)
            with trace:
                model(1)
                current={'leases':[{'owner':'a','generation':1}]};model(2);model(3)
                current={'leases':[{'owner':'b','generation':2}]};model(4)
            groups=trace.result()['checks'][0]['owner_contexts']
            self.assertEqual([g['executions'] for g in groups],[1,2,1])
            self.assertEqual(groups[1]['last_step'],3)
            self.assertEqual(groups[2]['context']['leases'][0]['owner'],'b')

    def test_control_is_test_authority_only_and_stops_only_its_trace(self):
        authorized='demoncat.runtime.vllm_ascend.worker_extension.qwen38.bootstrap.authorized'
        with patch(authorized,return_value=NS(authority=NS(source='YELLOW_DEDICATED_INSTANCE'))):
            with self.assertRaisesRegex(ValueError,'DEVELOPMENT_AUTHORITY_ONLY'):
                guard_control.control(NS(),'start',{'mechanism':'row2'})
        with tempfile.TemporaryDirectory() as d,patch(authorized,return_value=NS(authority=NS(source='BLUE_COMBINATION'))):
            trace,model,_=self.fixture(Path(d))
            worker=NS(**{guard_control.ATTRIBUTE:trace})
            trace.__enter__();model(2)
            result=guard_control.control(worker,'stop',{})
            self.assertIsNone(sys.gettrace())
            self.assertNotIn(guard_control.ATTRIBUTE,vars(worker))
            self.assertEqual(len(result['checks']),1)


if __name__ == '__main__':
    unittest.main()
