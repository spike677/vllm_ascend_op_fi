import hashlib
from pathlib import Path
import tempfile
import unittest
from framework_analysis.sources import SourceTree
from framework_analysis.function_slice import calls


class Tests(unittest.TestCase):
    def test_nested_calls_distinct_and_nested_function_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            raw=b'def sample(p, flag):\n    if flag:\n        q = p.clone()\n    def inner():\n        return p.bad()\n    return p.div_(q).argmax()\n'
            Path(d,'module.py').write_bytes(raw)
            tree=SourceTree(d,{'module.py':hashlib.sha256(raw).hexdigest()})
            g=calls(tree,'module.sample','image')
            self.assertEqual(len(g['calls']),3)
            self.assertEqual(len({r['id'] for r in g['calls']}),3)
            self.assertTrue(next(c for c in g['calls'] if c['callee']=='p.clone')['conditions'])
            self.assertFalse(g['data_flow']);self.assertFalse(g['qualification_granted'])

    def test_sha_and_missing_symbol_fail(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d,'module.py');p.write_bytes(b'def f():\n    return x()\n')
            sha=hashlib.sha256(p.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'UNRESOLVED'):
                calls(SourceTree(d,{'module.py':sha}),'module.missing','i')
            p.write_bytes(b'def f():\n    return y()\n')
            with self.assertRaisesRegex(ValueError,'SOURCE_SHA_CHANGED'):
                calls(SourceTree(d,{'module.py':sha}),'module.f','i')


if __name__=='__main__':unittest.main()
