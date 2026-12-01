import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from review_integrated_rows import job_identity


class IntegratedRows(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.job = root / 'kv14'
        (self.job / 'evidence').mkdir(parents=True)
        self.manifest = root / 'source_manifest.json'
        self.manifest.write_bytes(b'{"source":{}}\n')
        self.sha = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        (self.job / 'job.env').write_bytes(b'CASE=kv14\n')
        self.end = dict(exit_code=0, job_env_sha256=hashlib.sha256((self.job / 'job.env').read_bytes()).hexdigest())
        self.report = dict(reports={x:dict(source_manifest_sha256=self.sha) for x in ('a','b')})
        self.window = root / 'window.json'
        self.run = dict(root='/actual/run', controller=dict(isolation_removed=True,
            results=[dict(job='/actual/run/kv14',exit_code=0)]),
            isolation=[dict(event='start'),dict(event='end')])
        self.preflight = dict(status='PASSED',checks=dict(source=dict(sha256=self.sha)))

    def check(self):
        for path, data in [(self.job/'exit.json',self.end),
                           (self.job/'evidence/report.json',self.report),
                           (self.job/'evidence/no-model-preflight.json',self.preflight),
                           (self.window,self.run)]:
            path.write_text(json.dumps(data))
        return job_identity(self.job,self.manifest,self.window)

    def test_actual_job_manifest_and_ended_window(self):
        self.assertTrue(self.check()[1]['isolation_removed'])

    def test_one_drifted_suite_variant_rejected(self):
        self.report['reports']['b']['source_manifest_sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'REPORT_SOURCE'):self.check()

    def test_no_active_window_or_unrelated_job(self):
        original=copy.deepcopy(self.run)
        for change in ('active','job','end'):
            self.run=copy.deepcopy(original)
            if change=='active':self.run['controller']['isolation_removed']=False
            if change=='job':self.run['controller']['results'][0]['job']='/other/run/kv14'
            if change=='end':self.run['isolation'].pop()
            with self.subTest(change=change),self.assertRaises(ValueError):self.check()

    def test_changed_invocation_and_bad_preflight_rejected(self):
        self.end['job_env_sha256']='b'*64
        with self.assertRaisesRegex(ValueError,'JOB_ENV'):self.check()
        self.preflight['checks']['source']['sha256']='c'*64
        with self.assertRaisesRegex(ValueError,'PREFLIGHT_SOURCE'):self.check()

    def test_legacy_negative_source_link_is_explicit(self):
        target=self.job.with_name('missing_rank38_native');self.job.rename(target);self.job=target
        self.run['controller']['results'][0]['job']='/actual/run/missing_rank38_native'
        self.report={'status':'PASSED'}
        self.assertFalse(self.check()[1]['report_records_source'])
