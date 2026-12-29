"""Actual CLI, paired controller and per-worker binding with CPU cache operators."""
import sys
import unittest
import os
from copy import deepcopy
from unittest.mock import patch

import test_text_execution as prior
import test_cache_replica as fixture


class Entry(prior.Entry):
    def configure(self,c):
        fixture.install(self,c)
        return fixture.cache.NAMES

    def test_ungated_catalogue_cannot_grant(self):
        cache=fixture.cache
        cold=deepcopy(self.view)
        for row in cold['sites']:
            row['sites'][cache.ALIAS_NAME]=dict(candidate_only=False,reason='ALIAS_LAUNCHER_NOT_LOADED')
        self.assertEqual(set(cache.unavailable(cold)),{cache.ALIAS_NAME})
        with patch.dict(os.environ,DCAT_SERVICE_TRIAL_FILE=str(self.root/'absent')):
            listing=self.request('list',{})
            warm=cache.after_decode(cold,listing)
            self.assertEqual(warm,self.view)
            self.assertFalse(cache.unavailable(warm))
            self.assertNotIn('site',listing['sites'][cache.ALIAS_NAME])
            for k,v in (('active_key',{}),('inflight',1),('identity',[]),('ranks',listing['ranks'][:-1])):
                with self.assertRaisesRegex(ValueError,'CACHE_REFRESH_ROSTER'):
                    cache.after_decode(cold,dict(listing,**{k:v}))
            listing['sites'][cache.ADDRESS_NAME]['candidates'][str(cold['members'][0])]['witness']='other'
            with self.assertRaisesRegex(ValueError,'CACHE_REFRESH_DRIFT'):
                cache.after_decode(cold,listing)

    def replace_target(self):
        owner=self.case.runners[-1].owner
        owner.kv_cache[0]=owner.kv_cache[0].clone()

    def drive(self,i,key,data):
        self.assertEqual(data['max_tokens'],8)
        for idx,r in enumerate(self.case.runners):
            with patch.dict(sys.modules,r.loaded):
                if idx//2==self.answers%2:
                    for pos in range(9,9+data['max_tokens']):
                        r.execute_model(fixture.frame(pos,(key,),(1,),start=pos==9,packed=pos%2==0))
                else:
                    r.execute_model(fixture.frame(ids=(),pages=()))
        return 1

    def test_delayed_launcher_requires_unarmed_receipts_through_both_entries(self):
        from tools.service_validation import paired_cache,paired_text,paired_q4
        cache=fixture.cache
        original=self.files['startup']
        cold=deepcopy(original)
        for row in cold[0]['sites']:
            row['sites'][cache.ALIAS_NAME]=dict(candidate_only=False,reason='ALIAS_LAUNCHER_NOT_LOADED')
        self.files['startup']=cold
        permit=self.files.pop('permit-scope')
        for tag in ('catalogue','catalogue-command'):
            self.files.pop(tag)
        with patch.dict(os.environ,DCAT_SERVICE_TRIAL_FILE=str(self.root/'absent')):
            views,blocked=paired_cache.before_permit(self,**self.settings)
            self.assertEqual(views,original)
            self.assertFalse(blocked)
            with self.assertRaisesRegex(ValueError,'CACHE_ALREADY_STARTED'):
                paired_cache.before_permit(self,**self.settings)
        self.files['permit-scope']=permit
        self.command('catalogue',['dcat','list'])
        args=self.variant(cache.ALIAS_NAME)
        for program in ('dcat','dcatpfi-registry'):
            result=paired_text.execute_entry(self,**args,program=program)
            self.assertTrue(result['triggered'] and result['state_restored'])
        self.assertFalse(paired_q4.review(self.doc,**args)['qualification_granted'])
        self.files['cache-decode'][0]['input_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'ROUTE_COMPLETION'):
            paired_q4.review(self.doc,**args)

class LayeredEntry(unittest.TestCase):
    def test_active_and_empty_engines_both_programs(self):
        class Many(Entry):
            def configure(self,c):
                names=super().configure(c)
                fixture.many(self,c)
                return names
        case=Many()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.test_entries()
        for host in case.hosts.values():
            for owner in host.model_runner.calls:
                self.assertNotIn('_run_qsa',vars(owner))
                self.assertNotIn('do_kv_cache_update',vars(owner.impl))
