"""Provenance must stop at stale binaries or ambiguous source definitions."""
import ast
import io
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from tools.service_validation.contract_trace import product
from tools.service_validation.implementation_map import Index, _symbol, locations, descriptor_digest


class MappingChecks(unittest.TestCase):
    def test_catalogue_modes(self):
        by_model=product()
        plans=locations()
        self.assertEqual(set(plans),{s['mode'] for d in by_model.values() for s in d.values()})
        self.assertNotEqual(plans['repeat_counter'],plans['exponential_noise'])
        self.assertNotEqual(plans['misdirect_k'],plans['misdirect_kv'])
        self.assertNotEqual(plans['shared_int8'],plans['requant_scale'])
        self.assertNotEqual(descriptor_digest(dict(gain=96)),descriptor_digest(dict(gain=96.0)))

    def test_nested_and_duplicate(self):
        tree=ast.parse('class Site:\n def read(self): pass\n def read(self): pass\n')
        for key in ('read','Site.read','Site'):
            with self.assertRaises(ValueError):
                _symbol(tree,key)

    def test_select_exact_function_or_reject_source_change(self):
        path='fault_injection/b3/service_example.py'
        body=b'class Site:\n    @staticmethod\n    def apply(x): return x\n'
        with tempfile.TemporaryDirectory() as d, ZipFile(io.BytesIO(),'w') as z:
            f=Path(d)/path
            f.parent.mkdir(parents=True)
            f.write_bytes(body)
            z.writestr(path,body)
            ok=Index(Path(d),z)
            key,=ok.references('example:Site.apply')
            self.assertEqual(ok.functions[key]['first'],2)
            self.assertEqual(ok.functions[key]['last'],3)
            with self.assertRaisesRegex(ValueError,'DUPLICATE_LOCATION'):
                ok.references('example:Site.apply example:Site.apply')
            f.write_bytes(body.replace(b'return x',b'return 0'))
            with self.assertRaisesRegex(ValueError,'SOURCE_DRIFT'):
                Index(Path(d),z).references('example:Site.apply')
            with self.assertRaisesRegex(ValueError,'ARCHIVE_UNIQUE'):
                Index(Path(d),z).references('absent:read')
