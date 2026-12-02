import hashlib,json,tempfile,unittest
from pathlib import Path
from tools.seal_target_census import seal


class Census(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);(self.root/'dcatpfi_tools').mkdir()
        self.name='3.act_fn_output_fp16_round';self.ev=self.root/'run'/'evidence';self.ev.mkdir(parents=True)
        (self.root/'dcatpfi_tools'/'metadata.json').write_text(json.dumps(dict(mechanisms=[dict(mechanism=self.name,coverage=[dict(row=3,type='reuse')])])))
        raw=b'{}';(self.ev.parent/'source_manifest.json').write_bytes(raw);self.sha=hashlib.sha256(raw).hexdigest()
        self.report=dict(source_manifest_sha256=self.sha,session_deployment_sha256='b'*64,mechanisms=[dict(mechanism=self.name)])
        self.save()
        (self.ev/'approved-act_fn_output_fp16_round-rank0.jsonl').write_text(json.dumps(dict(events=[dict(site='actual.module.act',consumer_operator='actual.consumer')]))+'\n')
    def save(self):(self.ev/'report.json').write_text(json.dumps(self.report))
    def seal(self):return seal(self.root,self.ev,implementation_sha256='a'*64,source_manifest_sha256=self.sha,deployment_sha256='b'*64)
    def test_exact_frozen_identity_and_real_paths_only(self):
        out=self.seal();self.assertEqual(out['mechanisms'][0]['resolved_targets'],['actual.module.act'])
        self.assertFalse(out['qualification_granted']);self.assertEqual(out['mechanisms'][0]['resolved_target_count'],1)
    def test_stale_source_and_other_deployment_refuse(self):
        for key in ('source_manifest_sha256','session_deployment_sha256'):
            old=self.report[key];self.report[key]='c'*64;self.save()
            with self.subTest(key=key),self.assertRaises(ValueError):self.seal()
            self.report[key]=old;self.save()
    def test_missing_targets_cannot_be_synthesized(self):
        (self.ev/'approved-act_fn_output_fp16_round-rank0.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ValueError,'ACTUAL_TARGETS_MISSING'):self.seal()
