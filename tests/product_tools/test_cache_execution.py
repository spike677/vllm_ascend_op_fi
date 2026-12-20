"""Actual CLI, paired controller and per-worker binding with CPU cache operators."""
import sys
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
