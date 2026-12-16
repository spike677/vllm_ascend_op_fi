"""Blue measurement-only permit revoked before clean of a transient shared scale."""
import copy
import json
from pathlib import Path
import unittest

from review_admission21 import revoked_binding
from service_review20 import read_archive


ROOT=Path('.codex-tmp/dcat-blue-1215-service-vi22p')


@unittest.skipUnless((ROOT/'evidence.tar.gz').exists(),'archived vi22p fixture required')
class RevokeEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data,_,proof=read_archive(ROOT)
        assert proof['archive']=='e06a71c37b9258f3502cc095c9b7e6b300c18205653bd841e41a2701a35a7fdc'
        def get(key):
            return json.loads(data['device/attempt-0/shared_int8-dcat/'+key+'.json'])
        opened=get('open')
        cls.args=[opened['evidence']['permit'],opened,get('revoked-before-clean'),
                  get('close'),get('idle'),[0,1]]

    def test_before_is_live_after_is_empty(self):
        revoked_binding(*self.args,shared=True)
        self.assertTrue(all(r['final']['pins']==5 and r['report']['pins']==0
                            for r in self.args[3]['ranks']))

    def test_require_detached_report_and_no_live_work(self):
        for key,val in [('report',{}),('report',{'idle':False,'pins':0}),
                        ('report',{'idle':True,'pins':1}),('active_readers',1),
                        ('pending_streams',1),('pending_outputs',1),('synchronized',False),
                        ('local_cache_isolated',False),('hooks',1),('bindings',1),
                        ('leases',1),('owners',1),('bytes_verified',False)]:
            with self.subTest(key=key,value=val):
                args=copy.deepcopy(self.args)
                args[3]['ranks'][1][key]=val
                with self.assertRaisesRegex(ValueError,'REVOKE_RECOVERY'):
                    revoked_binding(*args,shared=True)

    def test_no_missing_writer_and_no_persistent_substitution(self):
        for key,val in [('pins',0),('persistent_writes',1),('missing',1),('mode','weight')]:
            args=copy.deepcopy(self.args)
            args[3]['ranks'][0]['final'][key]=val
            with self.assertRaisesRegex(ValueError,'REVOKE_RECOVERY'):
                revoked_binding(*args,shared=True)
