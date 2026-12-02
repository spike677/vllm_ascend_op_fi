import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from installed_wheel_probe import candidate_files,observe


class InstalledWheelProbe(unittest.TestCase):
    def test_source_import_cannot_claim_installed_wheel(self):
        with self.assertRaisesRegex(ValueError,'IMPORT_SHADOWED'):observe(0)

    def test_candidate_is_exact_release_three_wheels_and_verified_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'wheels').mkdir();rows=[]
            for i in range(3):
                raw=('fixture-'+str(i)).encode();name='wheels/'+str(i)+'.whl';(p/name).write_bytes(raw)
                rows.append(dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
            (p/'source-manifest.json').write_text('{}')
            manifest=dict(source_commit='a'*40,files=rows)
            (p/'candidate-manifest.json').write_text(json.dumps(manifest))
            result=candidate_files(p,p,dict(source_commit='a'*40))
            self.assertEqual(len([n for n in result if n.endswith('.whl')]),3)
            with self.assertRaisesRegex(ValueError,'RELEASE_MISMATCH'):candidate_files(p,p,dict(source_commit='b'*40))
            (p/'wheels/0.whl').write_text('changed')
            with self.assertRaisesRegex(ValueError,'ARTIFACT_SHA_MISMATCH'):candidate_files(p,p,dict(source_commit='a'*40))


if __name__=='__main__':unittest.main()
