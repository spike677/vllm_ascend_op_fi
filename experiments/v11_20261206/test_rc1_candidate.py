import pathlib,tempfile,unittest
from rc1_candidate import select


class CandidateSelectionTests(unittest.TestCase):
    def test_explicit_candidates_and_existing_c22_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=dict(source_manifest_sha256='a'*64)
            self.assertEqual(select(tmp,config),pathlib.Path(tmp).resolve()/'candidates/full-c22')
            for name in ('full-c23-diag1','full-c23-diag2','full-c23-r1','full-c23-r2','full-c23'):
                self.assertEqual(select(tmp,dict(config,candidate_name=name)).name,name)

    def test_unknown_traversal_or_unpinned_candidate_refuses(self):
        for name in ('../full-c22','full-c24','latest','/tmp/external'):
            with self.assertRaisesRegex(ValueError,'NAME'):select('.',dict(candidate_name=name,source_manifest_sha256='a'*64))
        for value in (None,'a'*63,'z'*64):
            with self.assertRaisesRegex(ValueError,'SHA'):select('.',dict(source_manifest_sha256=value))
