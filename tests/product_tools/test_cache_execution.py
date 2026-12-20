"""Actual CLI, paired controller and per-worker binding with CPU cache operators."""
import sys
from unittest.mock import patch

import test_text_execution as prior
import test_cache_replica as fixture


class Entry(prior.Entry):
    def configure(self,c):
        fixture.install(self,c)
        return fixture.cache.NAMES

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
