"""A historical match must stay tied to its original service, reader and scope."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.service_validation import paired_prior as blue


class ReceiptIdentity(unittest.TestCase):
    def setUp(self):
        self.view=dict(frontend=dict(run='first'),members=[8,3],
                       identity=[dict(rank=8,boot='a'),dict(rank=3,boot='b')])
        self.key=dict(owner='local',name='op',key=['first','local',2,'op'],site='root.*')
        self.stamp=dict(owner='local',service='first',generation=2,action='disable')
        self.workers=[dict(**x,**self.stamp,operation='close',ok=True,name='op',synchronized=True,
                           stage='applied',binding=None,idle_audit=True,restored=True,bytes_verified=True,
                           leases=0,owners=0,bindings=0,hooks=0) for x in self.view['identity']]
        self.reply=dict(outcome='applied',evidence=dict(operation='close',name='op',stamp=self.stamp,
                                                      applied=self.workers,site='root.*'))
        self.recipe=dict(name='op',consumer='reader',scope='root.*',semantic_version='2.0.0')
        self.dispatch=dict(filter=dict(module_glob='root.*'),geometry=dict(layers=[1]),
                           readers=[dict(qkv='root.q',index='root.i',branch='module')])
        self.slots={str(x['rank']):dict(**x,site='root.*',witness='slot'+x['boot'],
                                        dispatch=self.dispatch,ownership={},method='op.3')
                    for x in self.view['identity']}
        self.permit=dict(sha256='raw',targets=dict(op={'8':'slota','3':'slotb'}))
        self.site=dict(discovery=self.slots,permit='raw',site='root.*')
        self.row=dict(internal='op',target_filter=dict(module_glob='root.*'))
        self.targets=[[dict(name='root.i'),dict(name='root.q')] for _ in self.workers]

    def test_stopped_workers_in_original_order(self):
        def check(reply):
            blue._transition(reply,'disable',self.view,self.key,'close')
        check(self.reply)
        for ordered in (self.workers[:1],self.workers[::-1],[self.workers[0]]*2):
            with self.assertRaises(ValueError):
                check(dict(self.reply,evidence=dict(self.reply['evidence'],applied=ordered)))
        for key,value in [('rank',True),('boot','previous'),('generation',1),('synchronized',False),
                          ('hooks',1),('bytes_verified',False),('operation','open'),('leases',1)]:
            altered=deepcopy(self.reply)
            altered['evidence']['applied'][1][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(altered)

    def test_bound_objects_and_live_summary_are_distinct(self):
        def scope(site,targets):
            return blue._scope(self.view,self.permit,self.row,dict(sites=dict(op=site)),site,
                               targets,self.recipe)
        self.assertEqual(len(scope(self.site,self.targets)),2)
        for parts in ([dict(name='root.*')],[dict(name='root.i')]*2):
            with self.assertRaisesRegex(ValueError,'BLUE_PHYSICAL_TARGETS'):
                scope(self.site,[self.targets[0],parts])
        for key,value in [('witness','slota'),('boot','a'),('dispatch',dict(self.dispatch,filter={}))]:
            bad=deepcopy(self.site)
            bad['discovery']['3'][key]=value
            with self.assertRaisesRegex(ValueError,'BLUE_SELECTION'):
                scope(bad,self.targets)
        with self.assertRaisesRegex(ValueError,'BLUE_GRANT_DRIFT'):
            scope(dict(self.site,permit='canonical'),self.targets)

    def test_wave_order_and_real_counter(self):
        def reading(worker,n):
            attempts=dict(attempts=2,hits=n,consumed=n,skips=2-n,failed=0)
            state=dict(recipe=self.recipe,owner='local',targets=[dict(name='root.*',applied=n,failed=0)],
                       report=dict(attempts=attempts,reader='reader',readers=2))
            return dict(**worker,ok=True,value=state)
        status=dict(service='first',identity=self.view['identity'],active_key=self.key,
                    ranks=[reading(z,i) for i,z in enumerate(self.view['identity'])])
        def check(doc,prev=None):
            return blue._check_report(doc,self.view,self.key,self.recipe,prev)
        counts=check(status)
        self.assertEqual([(r['readers'],r['hits']) for r in counts],[(2,0),(2,1)])
        check(status,counts)
        for k,v in [('recipe',dict(self.recipe,semantic_version='2.1.0')),('owner','other'),
                    ('targets',[dict(name='root.q',applied=0,failed=0)])]:
            wrong=deepcopy(status)
            wrong['ranks'][1]['value'][k]=v
            with self.assertRaises(ValueError):
                check(wrong)
        mismatch=deepcopy(status)
        mismatch['ranks'][1]['value']['report']['reader']='other'
        with self.assertRaisesRegex(ValueError,'BLUE_READER'):
            check(mismatch)
        status['ranks'][1]=reading(self.view['identity'][1],0)
        with self.assertRaisesRegex(ValueError,'BLUE_COUNTERS'):
            check(status,counts)

    def test_later_evidence_cannot_fill_a_missing_archive(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)/'binding.json'
            link=dict(archive='old',semantic_version=None,wheel='a',source='old.json')
            row=dict(public='p',historical_only=[link])
            base.write_text(json.dumps(dict(schema='paired-source-join.1',wheel='a',
                qualification_granted=False,exports=[dict(task='q',commands=[row])])))
            case=dict(archive='new',source='new.json',task='q',same_installation=False,wheel='b',
                      combinations=[dict(public='p',cycles=[{},{}])])
            with patch.object(blue,'join',return_value=case),self.assertRaisesRegex(
                    ValueError,'BLUE_UNRESOLVED_LINK'):
                blue.supplement(base,[('review','tar')])
