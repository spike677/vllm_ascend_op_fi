import json
from pathlib import Path
import tempfile
import unittest
from framework_image_extract import extract,verify


class ExtractionTests(unittest.TestCase):
    def plan(self,root):
        return dict(schema='dcat.framework-extraction.v1',image_id='sha256:'+'a'*64,
            repo_digest='sha256:'+'b'*64,max_file_bytes=4096,max_total_bytes=8192,
            roots=[dict(name='framework',path=str(root),kind='python')],symbol_files=[])

    def test_sources_and_headers_preserved_weights_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=p/'src';source.mkdir()
            (source/'module.py').write_bytes(b'print(1)\r\n')
            (source/'operator.h').write_bytes(b'int op();\n')
            (source/'weights.safetensors').write_bytes(b'not copied')
            result=extract(self.plan(source),p/'out')
            self.assertEqual(set(result['files']),{'framework/module.py','framework/operator.h'})
            self.assertEqual(verify(p/'out')['files'],2)
            self.assertIsNone(result['s1']);self.assertIsNone(result['s2'])
            (p/'out/sources.tar.gz').write_bytes(b'corrupted')
            with self.assertRaises(AssertionError):verify(p/'out')

    def test_budget_failure_is_not_a_complete_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=p/'src';source.mkdir();(source/'a.py').write_bytes(b'x'*10)
            plan=self.plan(source);plan['max_total_bytes']=5
            with self.assertRaises(AssertionError):extract(plan,p/'out')
            self.assertTrue((p/'out/FAILED.json').exists())
            self.assertFalse((p/'out/manifest.json').exists())

    def test_reject_output_inside_input_and_unpinned_image(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder);(source/'a.py').write_bytes(b'x')
            plan=self.plan(source)
            with self.assertRaisesRegex(AssertionError,'OUTPUT_INSIDE_SOURCE'):extract(plan,source/'out')
            plan['repo_digest']='latest'
            with self.assertRaises(AssertionError):extract(plan,source.parent/'unused-out')


if __name__=='__main__':unittest.main()
