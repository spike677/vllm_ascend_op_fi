import shlex,tempfile,unittest
from pathlib import Path
from launcher import read_env
class FormalJob(unittest.TestCase):
    def test_formal_job_requires_pinned_sha_and_installed_wheels(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'job.env'
            base=dict(CASE='cross_text',IMAGE='sha256:'+'1'*64,SOURCE=d,MODEL=d,CARDS='2,5',TIMEOUT_SECONDS='900',INSTALLED_CANDIDATE='1',DCAT_FORMAL_REGISTRY_SHA='2'*64)
            def put(values):path.write_text(''.join(k+'='+shlex.quote(v)+'\n' for k,v in values.items()))
            put(base);self.assertEqual(read_env(path)['DCAT_FORMAL_REGISTRY_SHA'],'2'*64)
            put(dict(base,DCAT_FORMAL_REGISTRY_SHA='invalid'))
            with self.assertRaisesRegex(ValueError,'FORMAL_REGISTRY_SHA'):read_env(path)
            put({k:v for k,v in base.items() if k!='INSTALLED_CANDIDATE'})
            with self.assertRaisesRegex(ValueError,'FORMAL_INSTALLED'):read_env(path)
