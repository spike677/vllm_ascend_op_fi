import hashlib
import tempfile
from pathlib import Path
import types
import unittest
from unittest.mock import patch
from fault_injection.b3.stack import StackAdapter, SOURCES, binding_observation, compare, source_matches


class Subject:
    def forward(self,x):return x


class StackTests(unittest.TestCase):
    def test_source_match_drift_unknown_do_not_enroll(self):
        for value,expected in ((SOURCES['quant.dynamic'],'MATCH'),('f'*64,'DRIFT'),(None,'UNKNOWN')):
            adapter=StackAdapter(lambda _:value)
            r=adapter.check_source('quant.dynamic','installed.py')
            self.assertEqual(r['status'],expected)
            self.assertFalse(r['qualified'])
            self.assertEqual(SOURCES['quant.dynamic'],'ac9bd6ec05356b639665ec05ae21b19e1d0f0dc6723f7568b2f0ab70821285de')
            self.assertFalse(adapter.check_source('unreviewed','installed.py')['status']=='MATCH')

    def test_reads_existing_bytes_and_missing_path_is_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source.py';p.write_bytes(b'pass\n')
            a=StackAdapter();r=a.check_source('quant.dynamic',p)
            self.assertEqual(r['actual'],hashlib.sha256(p.read_bytes()).hexdigest())
            p.write_bytes(b'# drift\n')
            self.assertNotEqual(a.check_source('quant.dynamic',p)['actual'],r['actual'])
            self.assertEqual(a.check_source('quant.dynamic',Path(d)/'missing')['status'],'UNKNOWN')

    def test_same_signature_different_function_refused(self):
        obj=Subject();self.assertTrue(binding_observation(obj,'forward')['admissible'])
        original=Subject.forward
        obj.forward=types.MethodType(original,obj)
        self.assertTrue(binding_observation(obj,'forward')['admissible'])
        obj.forward=types.MethodType(lambda self,x:x,obj)
        self.assertFalse(binding_observation(obj,'forward')['admissible'])
        obj.forward=types.MethodType(original,Subject())
        self.assertFalse(binding_observation(obj,'forward')['admissible'])
        obj.forward=original
        self.assertFalse(binding_observation(obj,'forward')['admissible'])

    def test_no_property_or_proxy_getter_is_executed(self):
        class Trap:
            @property
            def forward(self):raise AssertionError('getter executed')
            @property
            def _inner(self):raise AssertionError('getter executed')
        r=binding_observation(Trap(),'forward')
        self.assertFalse(r['admissible']);self.assertIsNone(r['source_path'])

    def test_wrapped_function_does_not_become_baseline(self):
        def wrapper(self,x):return x
        wrapper.__wrapped__=Subject.forward
        obj=Subject();obj.forward=types.MethodType(wrapper,obj);obj._inner=Subject()
        r=binding_observation(obj,'forward')
        self.assertFalse(r['admissible']);self.assertEqual(len(r['wrapped_chain']),2)
        self.assertEqual(r['inner_references'][0]['attribute'],'_inner')

    def test_contract_types_missing_fields_and_empty_report(self):
        adapter=StackAdapter()
        self.assertFalse(adapter.report()['complete'])
        for kind in ('schema','abi','dtype','layout','binding','group'):
            self.assertEqual(adapter.check(kind,1,True,kind=kind)['status'],'DRIFT')
            self.assertEqual(adapter.check(kind,None,None,kind=kind)['status'],'UNKNOWN')
            self.assertEqual(adapter.check(kind,{'x':1},{'x':1},kind=kind)['status'],'MATCH')
        with self.assertRaises(ValueError):adapter.check('x',1,1,kind='wildcard')

    def test_runtime_bridge_preserves_explicit_mismatch(self):
        obj=types.SimpleNamespace(_source_sha=lambda _: SOURCES['rope.kernel'])
        self.assertTrue(source_matches(obj,'rope.kernel','file.py'))
        self.assertFalse(source_matches(obj,'rope.attention','file.py'))
        obj.stack_adapter=StackAdapter(obj._source_sha)
        self.assertTrue(source_matches(obj,'rope.kernel','file.py'))
        self.assertEqual(len(obj.stack_adapter.report()['checks']),1)


if __name__=='__main__':unittest.main()
